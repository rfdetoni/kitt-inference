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
    runtime_adaptive: bool,
    decode_probe: u8,
    decode_samples: u8,
    row_cost_us: u64,
}

impl Default for GatherWindow {
    fn default() -> Self { Self { budget_us: GATHER_MAX_US, rounds: 0, enabled: false,
        runtime_adaptive: false, decode_probe: 0, decode_samples: 0, row_cost_us: 0 } }
}

impl GatherWindow {
    pub(super) fn new(enabled: bool) -> Self { Self { enabled, ..Self::default() } }

    pub(super) fn with_runtime_calibration(mut self, requested: bool) -> Self {
        self.runtime_adaptive = requested && self.enabled;
        self
    }

    /// Time only one in eight real successful forwards. No extra decode passes.
    pub(super) fn decode_probe(&mut self) -> bool {
        if !self.runtime_adaptive { return false; }
        let sample = self.decode_probe == 0;
        self.decode_probe = (self.decode_probe + 1) % 8;
        sample
    }

    pub(super) fn observe_decode(&mut self, elapsed: Duration, rows: usize) {
        if !self.runtime_adaptive || rows == 0 { return; }
        let per_row = (elapsed.as_micros() / rows as u128).clamp(1, 100_000) as u64;
        self.row_cost_us = if self.decode_samples == 0 { per_row } else {
            let bounded = per_row.clamp((self.row_cost_us / 2).max(1), self.row_cost_us * 2);
            (self.row_cost_us * 7 + bounded) / 8
        };
        self.decode_samples = self.decode_samples.saturating_add(1);
    }

    pub(super) fn budget(&self) -> Duration {
        let full = !self.enabled || self.rounds == 0;
        let baseline = if full { GATHER_MAX_US } else { self.budget_us };
        // Keep the existing full-window co-arrival reprobe every 16 rounds.
        // Fast decode should not pay more than one quarter of a measured row
        // on routine queue gathering. Slow forwards keep the previous budget.
        let budget = if !full && self.decode_samples >= 3 {
            baseline.min((self.row_cost_us / 4).max(GATHER_MIN_US))
        } else { baseline };
        Duration::from_micros(budget)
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
    fn runtime_gather_measures_only_real_rows_and_preserves_periodic_probes() {
        let mut g = GatherWindow::new(true).with_runtime_calibration(true);
        let probes = (0..24).filter(|_| g.decode_probe()).count();
        assert_eq!(probes, 3);
        // First co-arrival keeps the old cap; take three fast real samples.
        g.observe(Duration::from_millis(2), 2, 2);
        for _ in 0..3 { g.observe_decode(Duration::from_millis(4), 4); }
        assert_eq!(g.budget(), Duration::from_micros(250));
        g.observe_decode(Duration::from_secs(10), 1); // one pause cannot undo calibration
        assert!(g.budget() < Duration::from_micros(300));
        for _ in 0..15 { g.observe(Duration::from_millis(2), 2, 2); }
        assert_eq!(g.budget(), Duration::from_micros(GATHER_MAX_US));
        let mut fixed = GatherWindow::new(false).with_runtime_calibration(true);
        assert!(!fixed.decode_probe());
        fixed.observe_decode(Duration::from_micros(1), 1);
        assert_eq!(fixed.budget(), Duration::from_micros(GATHER_MAX_US));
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
