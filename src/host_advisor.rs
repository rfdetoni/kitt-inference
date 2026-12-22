//! Advisory host-memory sampling for optional parked KV snapshots.
//!
//! Reads OS counters outside inference. The decode path never waits for the
//! sampler; stale or missing advice preserves the configured cache ceiling.

use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

const SAMPLE_INTERVAL: Duration = Duration::from_secs(2);
const MAX_SAMPLE_AGE: Duration = Duration::from_secs(6);
type Sample = (Instant, Option<u64>);
static HOST: OnceLock<Arc<RwLock<Sample>>> = OnceLock::new();

/// Start once, at model setup. Seed with the already measured startup headroom.
/// A failed sampler spawn leaves only the initial sample, which expires.
pub fn start(initial_available: Option<u64>) {
    let state = HOST.get_or_init(|| {
        let sample = Arc::new(RwLock::new((Instant::now(), initial_available)));
        let worker = Arc::clone(&sample);
        let _ = std::thread::Builder::new().name("kitt-host-advisor".into()).spawn(move || loop {
            std::thread::sleep(SAMPLE_INTERVAL);
            let next = (Instant::now(), crate::memory::available_ram());
            if let Ok(mut state) = worker.write() { *state = next; }
        });
        sample
    });
    // A subsequent model load may have consumed substantial RAM. Its fresh
    // setup measurement supersedes the previous model's sample when available.
    if let Ok(mut observed) = state.try_write() {
        *observed = (Instant::now(), initial_available);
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
        let sample = (now, Some(100));
        assert_eq!(fresh_sample(sample, now), Some(100));
        assert_eq!(fresh_sample(sample, now + MAX_SAMPLE_AGE + Duration::from_secs(1)), None);
    }

    #[test]
    fn missing_observation_is_not_an_exhausted_host() {
        assert_eq!(budget(100, 10, None), 100);
    }
}
