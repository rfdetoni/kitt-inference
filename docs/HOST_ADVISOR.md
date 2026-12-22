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
move sessions across engines, adapt cache allocation to CPU temperature, or implement a mandatory Apple
ANE/NPU backend. No decode-throughput gain is implied. Compare cache hit rate,
peak resident memory, and end-to-end latency on the same model and hardware
when evaluating it.

## Lookup policy and optional Core ML advisor

The same async sampler may restrict the native adaptive n-gram policy. Linux
reads a bounded set of CPU/SoC thermal zones and their reported trip points;
a reached passive trip limits drafts to two, a reached hot/critical trip to
one. Unknown readings do not restrict decoding. Opt in to a two-draft ceiling
when running on detected battery power with `KITT_HOST_BATTERY_POLICY=1`.
These are conservative advisory limits, **not** measured power-saving claims.
The lookup verifier retains responsibility for every accepted token.
`STRATA_NGRAM_ADAPT=0` disables the adaptive lookup policy and these lookup
restrictions (the independent parked-cache advisor remains active).

On macOS 13+, an operator may opt in to a persistent Core ML helper. It
accepts only four aggregate numeric values (accepted/offered fraction, offered
width fraction, expensive-round fraction, pressure) and emits a single byte
restricting the native ceiling, 0–16; 255 means no advice. It receives no text,
tokens or model identifiers. It additionally observes Apple's thermal state
and low-power mode. The helper is never started on Linux/Windows and never
spawned per token. It is disabled on errors/timeouts; advice expires with the
host sample. The default installation needs no helper, extra model or Python
package.

Example setup on a supported Mac with Xcode command-line tools, a user-approved
Core ML policy model, and available memory:

```sh
# Optional reference model generation (requires coremltools and NumPy in your
# separate build environment; this is an untrained heuristic, not a speed claim).
python tools/make_ane_policy.py /tmp/kitt-policy.mlmodel
xcrun coremlcompiler compile /tmp/kitt-policy.mlmodel /tmp
swiftc -O tools/kitt_ane_advisor.swift -o /tmp/kitt-ane-advisor
export KITT_ANE_HELPER=/tmp/kitt-ane-advisor
export KITT_ANE_MODEL=/tmp/kitt-policy.mlmodelc
# Run the ordinary KITT Inference with adaptive n-gram enabled.
```

Both configured paths must be absolute and exist; no shell or PATH lookup is
used. Keep the executable and model under operator control. A custom policy
must have one float-compatible multi-array input `features` of shape [4] and
one multi-array output `depth` of shape [1]; the helper bounds its result.
Core ML is configured to permit CPU and Neural Engine only. This **does not**
prove that an operation ran on ANE rather than CPU; qualify the helper with
macOS hardware instruments and compare against native lookup before use.
No ANE performance or compatibility was verified on the Linux build host.
