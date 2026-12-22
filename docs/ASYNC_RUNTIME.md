# Optional XKV pipeline and live runtime calibration

`kitt-inference xkv export ... --pipeline` overlaps staging the next layer on
the caller (including GPU-to-host reads on a GPU backend) with CRC/framing
and writes for the previous layer on a scoped writer thread. The rendezvous
channel has no queue, so at most two wire layers are live. The original output
format, host memory limits, saved-state validity rules and private-file
behavior are unchanged. CUDA can reuse a pinned buffer (up to 16 MiB; subject
to the export budget) and enqueue both checked K/V reads on a dedicated stream
before waiting for one blocking completion event. Short prefixes, unsupported
backends and failed page-lock allocation keep the ordinary read path. A
producer failure never emits END, and a writer failure stops production after
the current staging call. In-process consumers that supply a socket writer
must also set a write deadline. This does **not** overlap model prefill with
transfer, add a network endpoint, or measure GPU speedup. Small one-layer
exports keep the original serial path.

`KITT_INFERENCE_RUNTIME_ADAPT=1` enables two bounded adjustments:

- Continuous batching uses one in eight actual successful decode forwards to
  estimate per-row wall time. At least three samples are needed; a capped
  EWMA resists pauses. Routine gather windows cap at a quarter of observed
  per-row time, with the established 200 µs floor and periodic 2 ms reprobes.
  `KITT_INFERENCE_SCHEDULER_ADAPT=0` still disables adaptive gathering.
- The existing 2 s host advisor tightens optional n-gram draft depth under
  measured host RAM or Linux CPU/SoC thermal pressure without extra inference.
  It requires three consecutive less-restrictive observations to relax; stale
  or missing samples cannot block decoding. RAM thresholds use the existing
  cgroup-aware counters, not GPU temperature or an assumed VRAM size.

These are scheduler/work bounds; they do not swap models, change KV encoding,
or assign a different sampler. For comparison leave the flags unset, and use
the same input, model, backend and temperature across variants.

The socket overlap and wire-identity tests run on CPU. To qualify exact
offline XKV export and cold token parity on CUDA, run this explicitly on that
device (missing hardware fails rather than skipping):

```sh
cargo test --locked --test xkv_cli xkv_cuda_pipeline_exports_identical_state_and_tokens -- --ignored
cargo test --locked --lib cuda_xkv_pinned_readback_reuses_storage_and_preserves_bytes -- --ignored
```
