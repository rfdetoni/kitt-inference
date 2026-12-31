# KITT Inference

KITT Inference is an in-progress fork of RustingStrata, a Rust GGUF inference engine. Uses RustingStrata by Vasyl Trefilov. See [UPSTREAM.md](UPSTREAM.md), [NOTICE.md](NOTICE.md), and [LICENSE.md](LICENSE.md) for provenance, third-party notices, and licensing restrictions. The original author does not endorse this fork.

**Status:** the inference listener is loopback-only. An HTTP or HTTPS bridge with optional authentication and Avahi discovery is available for LAN use. Session routes are experimental. The listener rejects browser UI, administrative, file, MCP, and slot routes. Requests do not switch models; only a model selected at startup can be used. Comparative fork performance has not been measured.

## Build and run

Install Git and Rust 1.95 or later (including your platform's native C/C++ build tools). On Linux, download the source installer, inspect it and run:

```sh
curl -fsSLo install.sh https://raw.githubusercontent.com/rfdetoni/kitt-inference/main/install.sh
bash install.sh
```

On Windows, use PowerShell:

```powershell
Invoke-WebRequest https://raw.githubusercontent.com/rfdetoni/kitt-inference/main/install.ps1 -OutFile install.ps1
.\install.ps1
```

Both resolve the current main commit once, fetch and verify that exact SHA, build with `cargo build --release --locked` and smoke-test the new executable before replacing the previous one. The checkout's Cargo configuration targets the installing host's CPU (`target-cpu=native`), enabling AVX2 when available; explicitly supplied Rust flags can override it. Portable binaries may be much slower for CPU-side work. Pass `--rev FULL_SHA` (PowerShell: `-Rev FULL_SHA`) to reproduce an exact source revision or roll back deliberately. On Linux the destination is `~/.local/bin`; on Windows it is `%LOCALAPPDATA%\Programs\kitt-inference\bin`. Override with `--bin-dir` / `-BinDir` and add the selected directory to PATH manually. macOS can use the shell installer for source-build attempts, but macOS builds and acceleration are not yet qualified in CI.

Stop running inference processes before updating. Re-running the installer replaces only the binary; it does not remove models, persistent data or user settings. `kitt-inference update --check` compares the recorded build revision with main, and `kitt-inference update` prints the pinned installer commands instead of replacing a running executable. These are source installs, not signed prebuilt releases.

To build from an existing checkout instead:

```sh
cargo build --release --locked
./target/release/kitt-inference serve --help
./target/release/kitt-inference bench --help
```

With an existing local GGUF file, for example:

```sh
./target/release/kitt-inference serve --model /path/to/model.gguf --addr 127.0.0.1:8080
```

Add `--gpu` and a compatible installed backend when appropriate. Only load files you are authorized to use. Model and architecture notes are in [docs/MODELS.md](docs/MODELS.md); [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md) and [docs/HIP.md](docs/HIP.md) describe upstream hardware support, which has not all been validated in this fork.

The local API supports `/health`, `/props`, `/v1/status`, `/v1/models`, and inference endpoints including `/v1/chat/completions`. `/health` checks listener liveness, not model readiness. Model discovery lists the selected alias even during compilation/loading, then marks it `loaded: true`. Wait for `/v1/status` to report `state: "ready"` and the expected `loaded_model` before timing an inference request; its `backend` reports the actual backend, not merely the requested one. `/props` reports the same loaded-path capabilities, build revision when known and compile-time AVX2 support. Both `/props` and `/v1/status` expose `memory_placement` for a loaded main-engine model: local KV layers on host and GPU, the pinned host KV reservation, and bytes of mapped GPU-readable host weights. Other model paths report null. For isolated CUDA benchmark runs, point `KITT_INFERENCE_CUBIN_CACHE_DIR` to a persistent private cache directory (not writable by other users). This reuses cubins without importing other user state, credentials or calibration profiles. Configure a local key using `KITT_INFERENCE_API_KEY` rather than passing a secret in process arguments. See `serve --help` for the current flags. The inherited [usage guide](docs/USAGE.md) is still being migrated and is not remote deployment guidance.

For LAN use, `tools/kitt_tls_proxy.py` provides a bounded bridge to a loopback listener. Set `KITT_INFERENCE_API_KEY` on both the listener and bridge to require authentication; omit it on both for access without a key. A configured key must contain at least 32 printable ASCII characters. HTTP exposes conversation contents to the network; use it only on a trusted network. HTTPS uses a certificate for the selected private IPv4 address; clients must trust it. The bridge accepts one request per connection and is not a session service. LAN connectivity has not been tested from another physical machine.

For interrupted streams, start the bridge with `KITT_INFERENCE_LAN_DIAGNOSTICS=1` and compare its termination side, elapsed milliseconds and forwarded byte counts against the listener request log. Ordinary EOFs are otherwise quiet; relay I/O failures are always reported. Logs contain no request/response content, API keys or peer addresses. An EOF alone does not establish successful SSE completion.

When Avahi and the Python D-Bus and GLib bindings are available, `tools/kitt_mdns.py` advertises `_kitt-inference._tcp` on the selected interface after the endpoint reports a loaded model, and withdraws the service on shutdown. Use `--http` for HTTP or `--cert` for HTTPS. Announcements contain only the protocol version, server UUID and TLS flag. Discovery does not establish trust; direct access works without Avahi.

To check LAN access from a client without a GPU, use the example below when authentication is configured. For a keyless server omit the Authorization header. For HTTPS also copy the certificate, set `KITT_PROTOCOL=https` and `KITT_CERT` to its path; the address must match the certificate's IP or DNS name. This example uses Python's standard library and validates the certificate and hostname when using HTTPS:

```sh
export KITT_SERVER=192.168.1.10 KITT_PORT=8443
export KITT_PROTOCOL=http KITT_KEY_FILE="$HOME/kitt-api-key"
python3 - <<'PY'
import http.client, json, os, ssl

with open(os.environ['KITT_KEY_FILE'], encoding='ascii') as f:
    key = f.read().strip()
if os.environ['KITT_PROTOCOL'] == 'https':
    context = ssl.create_default_context(cafile=os.environ['KITT_CERT'])
    conn = http.client.HTTPSConnection(os.environ['KITT_SERVER'], int(os.environ['KITT_PORT']), context=context, timeout=120)
elif os.environ['KITT_PROTOCOL'] == 'http':
    conn = http.client.HTTPConnection(os.environ['KITT_SERVER'], int(os.environ['KITT_PORT']), timeout=120)
else:
    raise ValueError('KITT_PROTOCOL must be http or https')
body = json.dumps({'messages': [{'role': 'user', 'content': 'Reply with OK only.'}], 'max_tokens': 32,
                   'chat_template_kwargs': {'enable_thinking': False}})
conn.request('POST', '/v1/chat/completions', body, {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
response = conn.getresponse()
print(response.status, response.read().decode('utf-8'))
conn.close()
PY
```

State, cache, and data use separate KITT Inference directories. Existing RustingStrata files and weights are not migrated or deleted automatically. See [migration notes](docs/kitt-migration-baseline.md) and [calibration](docs/CALIBRATION.md) before reusing a previous installation. The source installer never invokes the upstream updater or migrates existing user data.

## Local inference optimizations

See [adaptive speculation, cache, OECP discovery and performance validation](docs/NEURALSPLICE.md). Hardware-specific results require a measured reference run.

Experimental [HorizonKV-inspired cache](docs/HORIZON_KV.md): exact encrypted MLA spill, bounded prefetch, optional residual and WHT host cache. All opt-in; no hardware performance claim.

### Version 0.2.13

- Native layer RPC v3: full checkpoint byte identity, strict protocol and build
  identification, loopback-first secure-tunnel deployment, and optional fixed
  worker layer assignment. Full verified GGUF provisioning remains necessary.
  See [RPC deployment and compatibility](docs/RPC.md). Cross-device GPU parity
  and throughput still require physical qualification.
- Experimental CPU RPC stage for dense Qwen2/Qwen3 text, F16 KV, measured RAM and bounded workspace; supports ARM64 Android builds. The Host still needs a GPU for distributed inference. Same-checkpoint CPU stage/reference hidden-logit parity is tested; no physical Android acceleration claim.

### Version 0.2.12

- Native Inkling 2 Mini: optional CPU Q8 cache and RAM-aware auto context, smaller hybrid GPU KV-growth reservations and adaptive small prefill chunks, independently checked speculative draft geometry and bounded n-gram verification.
- [Neutrino-2 compatibility and qualification](docs/NEUTRINO2.md): V5.1 proprietary weights are identified but intentionally not loaded as GGUF; the official runtime can be used separately through the Agent's OpenAI-compatible provider. The open base model is pinned separately.

### Version 0.2.11

- Native Youtu-LLM-2B dense MLA, exact GGUF geometry, tokenizer/template, absorbed key projection and one latent row per token. Host F32/F16/Q8, prefix reuse, RAM-aware auto context, experimental CUDA hybrid and F16 cache mirror. See [Youtu MLA qualification](docs/YOUTU_MLA.md).
- Pinned official Q8 and community Q4 weights; no new dependencies. Host-verified API microtask panel and native benchmark.

### Version 0.2.10

- Native Nemotron-H Cascade-3 (30B/A3B) reference path: Mamba-2 recurrent state, ReLU-squared routed and shared experts, and NoPE attention. GGUF geometry, tokenizer and model-specific chat template validated separately; see [qualification notes](docs/NEMOTRON_CASCADE3.md).
- Model panel records three exact community GGUF revisions and checksums, including the 9.72 GB low-memory variant. Low active parameter count does not mean all weights fit into 6 GB VRAM.

### Version 0.2.9

- Native fixed-depth CPU Ouro 1.4B: 24 shared physical blocks, 96 distinct logical K/V slots, four trained loops and the complete sandwich-normalization graph. Strict context/RAM checks, optional qualified F16 CPU cache (half the memory) and explicit unsupported GPU/adaptive-depth diagnostics. Pinned real-model tokenizer and F32 greedy/logit comparison against independent NumPy. See [Ouro qualification](docs/OURO_CANDIDATE.md).

### Version 0.2.8

- Native Nanbeige4.3-3B GGUF support: shared physical weights, independent logical K/V, intermediate RMSNorm, scored SentencePiece and official Jinja template.
- Add Qwen2.5-Coder, Llama 3.2, SmolLM3 and Granite 3.1 MoE: exact geometry checks, QKV biases where required, raw Q/K projections, adjacent rotary pairs and scaled Llama3 frequencies, NoPE layers and Granite routing/scaling. CUDA single-slot paths require physical hardware qualification.
- N-gram speculation now grows only when measured cost shows benefit, backs off costly no-match scans and bounds reprobe pauses. A controlled synthetic sequence of 256 no-match rounds performs 7 searches versus 72 before; this is not a GPU benchmark.
- [Pinned small-model panel](docs/LOCAL_SMALL_MODELS.md) includes quantizations through 9B and selected MoE architectures, supported paths and research candidates.

### Version 0.2.7
- Default memory-pressure recovery for plain dense Qwen3 on one discrete CUDA device: first use GPU-resident KV and existing bounded prefill chunk reductions; if real VRAM shortage remains, select a bounded host-backed suffix of attention layers, preserve the requested context, cache precision and VRAM/RAM margins. Explicit `STRATA_KV_HOST` settings override the automatic policy. This moves K/V, not general dense weights.
- A short, opt-in `calibrate-kv --placement --persist` comparison uses identical F16 or Q8 K/V, workloads, raw token IDs, logits and phase timings. The surviving profile is bound to the checkpoint, device, CPU, build and workload shape and automatically applied on compatible subsequent loads; failed or incompatible profiles fall back to the normal memory policy. See [placement qualification](docs/KV_CALIBRATION.md#quick-kv-placement-qualification).
- `/props` and `/v1/status` report actual local host/GPU KV layer counts, pinned host KV reservation and explicitly mapped weight bytes. Tests exercise planning and allocation contracts without claiming physical CUDA throughput gains.

### Version 0.2.6

- Report the discoverable exact model alias and load status on a rejected model request. A client must refresh the model list and explicitly select a matching id; requests never switch models.
- LAN relay I/O failure diagnostics report termination phase, duration and forwarded byte counts without request content, credentials or peer addresses. Opt in to EOF diagnostics for interrupted-stream investigation. Normal forwarding, authentication and timeout policy are unchanged.
- Loopback transport and model-discovery regressions cover the diagnostics; physical LAN interruption and long model-specific streams still require target-hardware evidence.

### Version 0.2.5

- Honor configured history-dependent penalties during deterministic GPU and parallel-slot generation. Use the loaded backend with full-logit sampling when raw greedy lookahead would ignore penalties; retain fast raw argmax for unpenalized greedy requests.
- The sampling change is covered by Rust regression tests; physical GPU throughput and small-model task quality must be measured on the target device.

### Version 0.2.4

- Distinguish liveness, model discovery and completed load. Status and model properties expose a consistent loaded model, actual backend and capabilities; readiness is only published after runner setup.
- Expose build revision and AVX2 compilation in model properties to identify stale or portable binaries.
- Document private persistent CUDA cubin caching for isolated benchmarks and host-native source installs. Physical GPU cache reuse and throughput require measurements on the target device.

### Version 0.2.3

- Explicit, opt-in per-layer host KV placement, checked RAM headroom, independent K/V staging sizes and global layer indices.
- Opt-in AVX2 IQ4_XS dense activation packing; CPU bit parity checked, not a GPU kernel or a universal speed improvement.
- Calibration rejects incomplete workload matrices and phase regressions; atomic profile writes and reversible defaults.
- Dense Qwen3 advertises its shared grammar and JSON schema paths for native Agent integration.
- Locked Linux/Windows source installer and exact-revision update workflow. GPU parity, Metal, SYCL and new model families still require implementation or hardware qualification.

### Version 0.2.2

- Harden Muse ATEM framing against ambiguous tool names, incomplete calls, typed JSON delimiters and literal tool-call examples in model prose. Correct the built-in namespaced examples for flat tool lists. Multiple invocations are accepted only for the declared recipient.
- Stream multi-slot prefill planning into bounded row buffers instead of building all token triples in advance, preserving the exact phase and slot order.
- Borrow DFlash-2 selector and DSpark Markov quantized tensors from the mapped checkpoint instead of making full host-side copies.
- Bound AMD integrated GPU GTT estimates by cgroup-aware host RAM and Linux TTM pinned-page headroom, including the driver's existing allocations; reject a mapped host allocation beyond measured headroom before invoking HIP. Unknown limits fall back to existing observations.
- Inspired by [Strata upstream](https://github.com/Niko1221/Strata/tree/dcdffb052c29d7268b7ada8e3e761ba32f438170); no new GPU kernels or hardware throughput claims. Dedicated Strata CUDA/HIP repacks, Intel SYCL, Apple Metal, new model families and Muse host-mapped attention require separate native implementation and physical raw-token/logit, memory and throughput validation before enablement.

### Version 0.2.1

- Recover the known legacy Ryzen preset from bundled tuning when its former checkout is absent, and document portable model selection.
- Preserve the authenticated external draft prefix after state snapshots.
- Reduce duplicated tokenizer storage and repeated CPU kernel dispatch, keep AVX2-specific helpers scoped correctly, and remove deprecated atomic usage.
- Remove inaccessible inherited listener dispatch and reduce unnecessary allocations.
- Validate portable and native CPU paths; physical GPU throughput is not inferred from these checks.

### Version 0.2.0

- Opt-in [CUDA paged KV](docs/CUDA_PAGED_KV.md) for supported dense Qwen3 F16 configurations, with same-owner prefix reuse and copy-on-write isolation.
- Optional [pipelined XKV export and runtime adaptation](docs/ASYNC_RUNTIME.md), with bounded staging and pressure-aware decode scheduling.
- [CUDA KV calibration](docs/KV_CALIBRATION.md) reports raw token/logit parity and measured latency before recommending a local profile. It does not change defaults.

Native warm-start snapshots and handoff layout fingerprints include the engine version. Use a new prompt-cache file and run the same engine version on both sides of a native handoff. XKV1 framing is unchanged. No CUDA speedup is claimed without a physical benchmark.

## Development

```sh
cargo test --locked --test serve
cargo test --locked
```

Tests requiring GPU hardware or a model can skip when their prerequisites are unavailable; a skipped test does not establish backend support. See the continuation requirements in [PROMPT_CONTINUACAO.md](PROMPT_CONTINUACAO.md) for outstanding work and the [upstream documentation index](docs/README.md) for historical reference.

Debug and test profiles disable debug symbols and incremental compilation to limit build artifacts. Tests use Cargo's unoptimized default for faster compilation; set `CARGO_PROFILE_TEST_OPT_LEVEL=3` for performance-sensitive tests. Set `CARGO_PROFILE_DEV_DEBUG=1` or `CARGO_PROFILE_TEST_DEBUG=1` when source-level debugging is needed. Existing build artifacts are not removed automatically.
