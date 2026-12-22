//! Bounded scheduling rules for continuous batching. Admission uses only
//! local queue age, slot ownership and exact cached token prefixes.
use std::cmp::Reverse;
use std::time::Duration;

pub(super) const MAX_BYPASS: Duration = Duration::from_millis(250);
pub(super) const LOOKAHEAD: usize = 8;
const GATHER_MAX_US: u64 = 2_000;
const GATHER_MIN_US: u64 = 200;
const GATHER_PROBE_EVERY: u8 = 16;

pub(super) fn queue_rank(age: Duration, held: usize, index: usize) -> (bool, usize, usize) {
    let overdue = age >= MAX_BYPASS;
    (!overdue, if overdue { 0 } else { held }, index)
}

pub(super) fn reused_prefix(keys: &[u32], slot_ids: &[u32], same_owner: bool) -> usize {
    if same_owner && keys.starts_with(slot_ids) { slot_ids.len() } else { 0 }
}

pub(super) fn slot_rank(
    reused: usize, reserved: usize, last_freed: u64, slot: usize,
) -> (usize, Reverse<usize>, Reverse<u64>, Reverse<usize>) {
    (reused, Reverse(reserved), Reverse(last_freed), Reverse(slot))
}

/// Avoid coupling nearly empty prefills to a much longer cold prompt. Keep
/// small absolute differences batchable, and otherwise bound relative skew.
pub(super) fn comparable_work(min: usize, max: usize) -> bool {
    max <= min.saturating_mul(4).saturating_add(64)
}

pub(super) struct GatherWindow {
    budget_us: u64,
    rounds: u8,
    enabled: bool,
}

impl Default for GatherWindow {
    fn default() -> Self { Self { budget_us: GATHER_MAX_US, rounds: 0, enabled: false } }
}

impl GatherWindow {
    pub(super) fn new(enabled: bool) -> Self { Self { enabled, ..Self::default() } }

    pub(super) fn budget(&self) -> Duration {
        let full = !self.enabled || self.rounds == 0;
        Duration::from_micros(if full { GATHER_MAX_US } else { self.budget_us })
    }

    pub(super) fn observe(&mut self, elapsed: Duration, waiting: usize, active: usize) {
        if !self.enabled || active < 2 || waiting == 0 { return; }
        self.rounds = (self.rounds + 1) % GATHER_PROBE_EVERY;
        if waiting >= active {
            // A fully assembled batch exposes its actual co-arrival delay.
            let us = elapsed.as_micros().saturating_add(250).min(GATHER_MAX_US.into()) as u64;
            self.budget_us = (self.budget_us * 3 + us) / 4;
        } else if waiting == 1 {
            // Waiting yielded no batching. Periodic full-window probes allow
            // the budget to recover when a different traffic shape arrives.
            self.budget_us = self.budget_us * 3 / 4;
        }
        self.budget_us = self.budget_us.clamp(GATHER_MIN_US, GATHER_MAX_US);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_ages_owners_without_removing_fresh_request_fairness() {
        let fresh = MAX_BYPASS - Duration::from_millis(1);
        assert!(queue_rank(fresh, 0, 1) < queue_rank(fresh, 2, 0));
        assert!(queue_rank(MAX_BYPASS, 2, 0) < queue_rank(fresh, 0, 1));
        assert!(queue_rank(MAX_BYPASS, 3, 0) < queue_rank(MAX_BYPASS, 0, 1));
    }

    #[test]
    fn scheduler_preserves_exact_owner_cache_without_eviction_on_ties() {
        assert_eq!(reused_prefix(&[1, 2, 3], &[1, 2], true), 2);
        assert_eq!(reused_prefix(&[1, 2, 3], &[1, 2], false), 0);
        assert_eq!(reused_prefix(&[1, 2, 4], &[1, 2, 3], true), 0);
        assert!(slot_rank(8, 99, 80, 1) > slot_rank(0, 0, 0, 0));
        assert!(slot_rank(0, 0, 80, 1) > slot_rank(0, 90, 0, 0));
        assert!(slot_rank(0, 0, 0, 1) > slot_rank(0, 0, 80, 0));
    }

    #[test]
    fn scheduler_batches_similar_prefill_costs_not_cold_outliers() {
        assert!(comparable_work(1, 64));
        assert!(comparable_work(128, 256));
        assert!(!comparable_work(1, 8192));
        assert!(comparable_work(usize::MAX, usize::MAX));
    }

    #[test]
    fn scheduler_gather_backs_off_but_reprobes_for_a_changed_workload() {
        let mut gather = GatherWindow::new(true);
        let full = gather.budget();
        for _ in 0..15 {
            gather.observe(full, 1, 2);
            assert!(gather.budget() < full);
        }
        assert_eq!(gather.budget(), Duration::from_micros(GATHER_MIN_US));
        gather.observe(full, 1, 2);
        assert_eq!(gather.budget(), full);
        gather.observe(Duration::from_micros(1400), 2, 2);
        assert!(gather.budget() > Duration::from_micros(GATHER_MIN_US));
        assert!(gather.budget() < full);
        let mut fixed = GatherWindow::new(false);
        fixed.observe(full, 1, 2);
        assert_eq!(fixed.budget(), full);
    }
}
