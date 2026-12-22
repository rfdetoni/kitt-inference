# Host-memory advisor (Neural Conductor-inspired)

KITT Inference can keep optional host copies of GPU conversation state to
reuse prefixes. The configured cache budget remains an upper bound. On Linux,
host headroom is also bounded by each finite cgroup v2 ancestor's limit minus
current usage (or the v1 memory controller when present). This is deliberately
conservative: reclaimable file cache is not counted as uncommitted headroom.

The std-only host advisor takes an initial measurement during model setup,
then samples every two seconds outside inference. New optional parked snapshots
are limited to current measured headroom minus the configured RAM margin.
If the observation is unavailable, stale (over six seconds), or a sampling
lock is busy, the prior static policy remains effective. There is no wait or
hardware query per token. Existing live KV state and explicit slot operations
are unchanged; a declined optional snapshot is not a failed inference request.

This is advisory admission control, not a hard real-time memory reservation;
other processes can allocate RAM after sampling. It does not spill KV to disk,
move sessions across engines, adapt to CPU temperature, or implement an Apple
ANE/NPU backend. No decode-throughput gain is implied. Compare cache hit rate,
peak resident memory, and end-to-end latency on the same model and hardware
when evaluating it.
