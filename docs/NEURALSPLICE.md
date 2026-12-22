# NeuralSplice-inspired local inference

The native engine keeps its existing inference loop, native MTP/DFlash and
n-gram drafters. No second model, process or VRAM allocation is needed for the
new n-gram controller. Inspiration: [NeuralSplice architecture](https://github.com/joshuaswarren/neuralsplice/blob/main/docs/architecture.md)
and [OECP draft](https://github.com/joshuaswarren/neuralsplice/blob/main/docs/standard/SPEC.md).
The code is integrated into KITT's existing Rust implementation; the upstream
license and notices remain applicable to the respective projects.

## What is enabled

- For the existing opt-in n-gram paths the CPU controller adjusts draft width,
  backs off on failed lookups or unprofitable measured rounds, and periodically
  probes again. A standalone scalar timing sample is taken no more frequently
  than every 32 lookup rounds; cooldown rounds also inform the scalar estimate.
  No predicted performance number is a hardware result. Set `STRATA_NGRAM_ADAPT=0`
  to compare against fixed-depth lookup; use the existing `calibrate spec` for
  per-model and per-corpus settings.
- Experimental greedy constrained n-gram verification is opt-in only:
  `KITT_INFERENCE_EXPERIMENTAL_CONSTRAINED_SPEC=1`. It uses the actual host
  grammar/bias/penalty sampler and rolls back unwanted rows. The admissible
  single-device attention configurations are intentionally narrow; recurrent
  layers, mixed draft heads, phased reasoning and unsupported modes stay on the
  established scalar path. See [usage](USAGE.md).
- The [host advisor](HOST_ADVISOR.md) asynchronously samples available RAM,
  bounds new parked snapshots and preserves live inference state. It also
  respects the configured RAM cap. It is not an ANE implementation.
- Optional disk-cache snapshots use a new `KITTPC02` format with full mapped
  model identity, backend and layout checks, bounded lengths and stream digest.
  The original cache is not rewritten if incompatible. Existing disk-cache
  users should choose a new path. Digests detect corruption, not authenticity;
  these are local private files, not authorized network-transfer payloads.
- [OECP discovery](OECP.md) advertises observed facts and read-only telemetry.
  `supported_levels` is empty until the actual reference-mode conformance
  contract is implemented and validated. It does not grant remote access or
  claim split-layer / KV-transfer support.

## Measuring a real gain

Use the same model file, quantization, backend, device, context window, draft
configuration and workload. Choose a disposable reference host and do not run
both servers concurrently on a GPU without capacity. Run a direct fixed-depth
baseline with `STRATA_NGRAM_ADAPT=0`, then the candidate with the environment
flag unset. Repeat with an A/B/B/A order if feasible, switching only one flag
at a time. For the experimental grammar path, keep its flag off in baseline and
on in candidate; use the real GPU raw-token parity test before any promotion:

```sh
cargo test --locked --test gpu_model constrained_ngram_matches_serial_greedy -- --nocapture
```

A skipped GPU test is not a pass. To measure the actual HTTP path (loopback,
no server startup or reset; explicit selected resident model), capture separate
arms in different files:

```sh
python3 tools/neuralsplice_gate.py capture --model MODEL --label baseline --output baseline.json
# Run the selected candidate using the same model and configuration.
python3 tools/neuralsplice_gate.py capture --model MODEL --label candidate --output candidate.json
python3 tools/neuralsplice_gate.py compare baseline.json candidate.json
```

The capture uses fixed code, schema-constrained and reasoning workloads, greedy
sampling, redacted response digests, TTFT, wall time and actual usage/timings.
No raw prompt or response in the reports. Cache counts must match between arms;
unknown counters do not certify a win. Exit 0 is a measured non-regression of
this panel with text/structure parity and matching generated token counts, not
a guarantee of raw token-ID or numerical parity. Record GPU, driver, binary SHA,
model checkpoint and power state separately; do not attribute results from
unequal cache conditions or different models to the controller.

## Distribution and accelerators

See [native prefill/decode handoff](NATIVE_HANDOFF.md) for experimental
compatible `kitt-state/1` transfer, and [host advisor](HOST_ADVISOR.md) for the
optional Core ML policy helper. Neither feature is a claim of hardware speedup
or OECP L2 parity. The optional NeuralSplice-compatible provider in the Agent
CLI can use an explicitly configured gateway, leaving external-engine routing
to the gateway. The native transfer rejects incompatible checkpoints and
layouts; the existing native multi-device/RPC support is independent.

Transfer only if measured prefill savings exceed export + transfer + import +
queue cost. A 7.5 GB state alone has a theoretical lower bound of 60 s on a
1 Gbit/s link, even before serialization. Keeping a warm session on one engine
is often cheaper. Validate on the actual pair before deploying; support for
the full cross-engine XKV1 contract, other NPU backends and GPU parity is not certified.
See [experimental offline XKV1](XKV.md) for the bounded dense-f16 Qwen3 reader, writer and explicitly verified import path.

## Follow-on performance work

- [Host KV block sharing](PARKED_KV.md) deduplicates byte-equal, same-owner
  prefix blocks between parked histories, preserving the native wire format.
  This is host RAM optimization, not GPU PagedAttention.
- [Structured grammar memoization](GRAMMAR_CACHE.md) reuses exact repeated
  parser checks under the existing work budget and keeps user schemas private.
- [XKV layer pipeline](XKV.md) inspects or stages layers with bounded wire
  memory, and reuses the native attention layout only after complete validation.
- The scheduler and lookup-controller changes retain measured calibration;
  they do not assume an unrelated draft model can accelerate a checkpoint.

All benchmark inputs and scopes are described in the linked documents. Real
GPU/LAN throughput, prefill-over-wire overlap, hybrid/recurrent and mixed or
quantized cross-engine state execution are separate qualification work. A
successful tiny CPU wire roundtrip does not establish those speedups.

### Further native optimization (opt-in qualification)

- [CUDA VMM physical KV pages](CUDA_PAGED_KV.md) map independently allocated
  device pages into contiguous virtual tensors, with same-owner prefix sharing
  and copy-on-write. Existing attention kernels are retained.
- [KV calibration](KV_CALIBRATION.md) qualifies independent K/V precision and
  available CUDA dispatch choices against cold F16 raw IDs and logit drift.
- [Asynchronous runtime controls](ASYNC_RUNTIME.md) describe bounded XKV
  post-prefill staging/CRC/write overlap and measured, hysteretic host and
  scheduler pressure handling. Neither feature claims fully overlapped
  prefill over a LAN or universal kernel performance.

These paths are deliberately opt-in; actual GPU measurements and raw parity
qualification are required before promoting a new default. The baseline
contiguous backend and established execution routes remain available.
