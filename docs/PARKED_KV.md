# Shared host pages for parked KV

When a local GPU model parks alternative conversation histories, the CPU
snapshots can reuse immutable 256 KiB KV blocks for their common prefix.
Short prefixes and unrelated histories stay in the original flat representation.
A new snapshot considers only the best prefix candidate in this loaded model.
The owner, shape and token IDs must match first; CRC32 and exact byte equality
then bind each shared block. A mismatch ends sharing for that tensor, and
recurrent state buffers stay independent. No pages are shared between owners.

Accounting charges unique allocations, token IDs and metadata against
`--cache-ram`; only the newest states that fit are kept (at most 64). A stored
system prefix can be copied and a retained state can be shortened without
reallocating its already shared complete blocks. File and transport budgets
continue to count logical bytes, not in-process sharing. **KITTPC02 and XKV1
wire bytes are unchanged.**

This is **host-side deduplication**, not GPU paged attention. GPU slots still
use contiguous allocations; saving contacts the GPU as before, and restoring
a shared state uploads the blocks at their original offsets. The first
matching branch pays the cost of splitting the shared blocks. This reduces
parked host memory, but does not establish lower GPU latency or fewer GPU
transfer bytes.

```sh
cargo test --locked --lib parked_ -- --nocapture
```

The synthetic fork test uses eight histories with a common 96-token stem,
16 independent tokens, and four 8 KiB KV rows per token. It checks unique
resident allocations, eviction, distinct owners and the exact reconstructed
bytes. The stub backend test checks native encoding/restore with pages.
Physical GPU performance benefits still require hardware measurement.

On the synthetic fixture, allocated KV buffers alone fall from 28,672 to
7,171 KiB (about 75%). Including parked metadata, the unit test reports
29,371,072 bytes unshared and 7,354,240 bytes shared. A separate release-mode Linux check of those same buffers in five
fresh processes per mode sampled the baseline and final `Anonymous` line in
`/proc/self/smaps_rollup`: median growth was 28,812 KiB unshared versus
8,220 KiB shared. Those are synthetic host-memory measurements, not production
RSS, GPU transfer latency or throughput.
