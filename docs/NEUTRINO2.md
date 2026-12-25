# Neutrino-2 and Inkling 2 Mini

**Native support for the original Neutrino-2 weight file is not available.** Do not rename its
`.weights` files to `.gguf` or run them through the older FV5 decoder. KITT rejects these
formats explicitly rather than silently substituting another checkpoint.

## Upstream release

[Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2/tree/8b242b071c7ff77d34a57c42deb4450d36ce7c27)
is a compressed derivative of [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
The base has 24 physical blocks, 12 recurrent core blocks visited three times, and 48 logical
layer visits per token; each visit has its own causal state. The vendor reports 4.80 GB of
server weights, a 131,072-token context and optional 131 MB speculative draft. These results
are specific to the vendor runtime and hardware, not KITT performance claims.

| Exact model release | File | Bytes | SHA-256 |
|---|---|---:|---|
| 8b242b071c7ff77d34a57c42deb4450d36ce7c27 | neutrino-2-server.weights | 4,795,427,584 | 6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be |
| same | neutrino-2-mac.weights | 4,841,920,896 | 08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2 |

The server magic is `FERMV510` (compressed JSON header, V5.1 wire layout); the Mac magic
is `FV51MAC1` (V5.1 Mac layout). Both expose tensor descriptors, but the original V5.1
codebook/reconstruction and rotations have not been published with a complete independently
reproducible converter. The vendor's [older FV5 fork](https://github.com/fermionresearch/llama.cpp/blob/fermion-fv5/FORK_NOTES.md)
targets Qwen3-based models, not this looped architecture. The independent Townbox compact
WebGPU derivative prunes experts and is not a lossless conversion of the original.

The offline inspector validates published headers and extents, and optionally streams the
entire pinned SHA-256. It does not decode weights or execute vendor software:

```sh
python3 tools/neutrino_inspect.py /path/to/neutrino-2-server.weights --verify
```

Fermion's [Community License 1.1](https://huggingface.co/FermionResearch/Neutrino-2/blob/8b242b071c7ff77d34a57c42deb4450d36ce7c27/LICENSE.md)
applies to weights and their derivatives: separate terms from the Apache-2.0 base model,
commercial registration/licensing requirements, attribution ("Powered by Neutrino, Fermion Research"), and restrictions on training other
models with its outputs/activations. KITT distributes neither the weights nor the vendor runtime.
Do not feed its outputs into a workflow intended to train/distill unrelated language models.

## Use the actual Neutrino-2 through its official server

For a compatible device, the vendor supplies the OpenAI-compatible server. Its current listed
NVIDIA minimum is 8 GB VRAM (Turing or newer); a 6 GB RTX 2060 is below that minimum.
Check the release's [official installation and requirements](https://www.fermionresearch.com/models/neutrino-2/)
and accept the license before installation. With `fermion-research` already installed:

```sh
fermion doctor
fermion serve neutrino-2 --kv auto
```

KITT Agent can use its normal OpenAI-compatible provider at `http://127.0.0.1:8000/v1` with
model `neutrino-2` (verify the actual alias with `GET /v1/models`). This is a separate runtime,
not native KITT Inference support. No cloud transfer or vendor runtime dependency is introduced
by the KITT changes. On supported hardware the vendor requires its own implementation for
Fermion-KV and the proprietary draft.

## Native alternative for KITT Inference

The Apache-2.0 Inkling 2 Mini GGUF variants use KITT's existing looped MoE execution.
The compact variants in [model-panel.tsv](../tools/model-panel.tsv) are **not Neutrino-2**:
they use different quantizations. Weights alone exceed 6 GB VRAM, so native hybrid offload
to system RAM is useful; enough available RAM and a context budget are still necessary.

```sh
M=Inkling-2-Mini-AD-IQ1_S.gguf
STRATA_DS_GPU=0 kitt-inference serve --model "$M" --cpu-kv f16 --ctx auto --mtp 0 --addr 127.0.0.1:8080
# Experimental opt-in quantized CPU cache:
STRATA_DS_GPU=0 kitt-inference serve --model "$M" --cpu-kv q8 --ctx auto --mtp 0 --addr 127.0.0.1:8080
# GPU/hybrid: start small, preserve safety margin, and qualify on actual hardware:
STRATA_DS_GPU=1 kitt-inference serve --model "$M" --backend cuda --ctx 4096 --vram-margin 512 --mtp 0 --addr 127.0.0.1:8080
```

The CPU planner charges common tensors, a routed expert working-set allowance, logical
full/sliding attention slots, cache copies and scratch. A memory-mapped model may evict unused
expert pages; it may run slower under pressure. Explicit CPU cache or auto context presently
require `STRATA_DS_GPU=0` and single-slot text without explicit drafts, RPC or projector.
Q8 uses 32 signed values plus a four-byte scale (36 bytes instead of 64 bytes in F16),
a 43.75% cache payload reduction, not a 43.75% reduction in total RAM. This format is not Fermion-KV.
Keep F16 for the reference; measure accuracy and speed before using Q8 permanently. On a slow CPU,
set `KITT_INFERENCE_WARMUP=0` to skip the artificial 512-token startup prefill; this moves cold page
faults and initial computation to the first actual request.

For the pinned 24-block, 48-visit Inkling geometry (8 full and 40 sliding visits), ideal cache payload
with all sliding windows full is 1.156 GiB (F16) / 0.650 GiB (Q8) at 32K, and 4.156 GiB /
2.338 GiB at 131K. Actual CPU allocation also includes spare sliding-window rows, Vec capacity,
checkpoints, weights and scratch; these values are not measured resident RAM.

The GPU code continues to use native mixed KV types, expert slabs/cache and CPU expert
execution. 0.2.12 avoids reserving all old KV buffers during sequential growth, accounts for
mixed K/V widths, and allows prefill chunks below 256 rows under VRAM pressure. GPU
qualification still needs physical hardware; no 6 GB throughput or stability claim is made.

For a measured target-compatible draft use the pinned [Vultr DSpark GGUF](https://huggingface.co/vultr/Inkling-2-Mini-GGUF/blob/aa07995cc2535f3208349a887a93c18ba4ed550b/dspark-Inkling-2-Mini-Q8_0.gguf)
on the GPU path. It is not the proprietary Fermion head; matching geometry alone is not a
speed or quality qualification. Native standalone n-gram verification now uses measured
cost feedback; batches are bounded by the response and context capacity, and disabled
when forced thinking-budget rewriting could invalidate the accepted suffix. Native DSpark state is capped at 32K and released when the prefix is no longer valid or the cap is crossed; n-gram remains independent.

## Real-reference qualification

Local validation on 0.2.12 completed 1,042 regular Rust tests (51 ignored), 12 Python
inspector tests, five Linux installer tests and portable x86-64 all-target warnings-as-errors.
The 404,128,640-byte pinned DSpark artifact was downloaded and SHA-256 verified; its
loader passed the actual target geometry check and cache-cap lifecycle test. This is
not a GPU speculative-decode benchmark.

The 6,881,463,904-byte AtomicChat GGUF was fully SHA-256 verified. On a 4 GiB planner
cap, real CPU server loads reported ready with 1,024 (F16) and 2,048 (Q8) context tokens
and different semantic fingerprints. This is a startup memory plan, not measured steady-state
RSS or a long-context run. The separate 7.76 GB Unsloth pin was metadata-verified only.

Use the exact pinned GGUF on both engines and a local llama-server. The standalone gate
collects a CPU reference then scores the saved token IDs, so only one model needs to sit
in memory at a time:

```sh
# Start llama-server with the exact same GGUF, CPU, context 256, temp 0.
python tools/inkling_gate.py --model "$M" --reference inkling-reference.json --port 8199
# Stop llama-server first.
python tools/inkling_gate.py --model "$M" --reference inkling-reference.json --bin target/release/kitt-inference --json-out inkling-gate.json
```

The pinned fixture [atomic-iq1-b13368.json](../tests/fixtures/inkling/atomic-iq1-b13368.json)
was produced by the CPU release of llama.cpp b13368 (archive SHA-256
`20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83`).
On the exact same AtomicChat GGUF, the short three-prompt teacher-forced comparison
gave F16 8/9 and Q8 9/9 top IDs versus llama.cpp (F16/Q8 agreement 8/9). The strict
all-identical gate therefore returned nonzero. At the only top-ID discrepancy the native
F16 top-two log-probability gap was 0.07547; Q8 changed their order. This is not proof
of general Q8 superiority or lossless cache conversion.

Using the release binary through the updated launcher, CPU context 256, PP8/TG4, one
repetition each, F16 measured 3.4 prefill / 3.6 decode tok/s; subsequent Q8 measured
5.0 / 3.6 tok/s. Cache warmness differs between these short runs, so no speedup is claimed.
A real Q8 OpenAI-compatible HTTP request with a strict JSON schema returned the correct
`{"result":4}` object, but generated trailing whitespace until the 20-token cap
(`finish_reason=length`). This is a valid JSON payload, **not** a successful end-to-end Agent
completion. No full Agent task or physical CUDA qualification is claimed.

The script checks the local checkpoint SHA and fails on disagreement; the reference server
must be launched with that same file. Passing a small token gate would not qualify sustained
long-context retrieval, coding tasks, or physical CUDA output. The separate physical gate should
measure identical GPU/hybrid/CPU workloads at the same context and precision before promoting
the fastest mode.

Native original-format loading becomes eligible when the complete, legally reusable V5.1
reconstruction specification or a verified lossless conversion and an independent numerical
reference exist. Proprietary speculative head and Fermion-KV also require independent qualified
implementation; no external provider is silently substituted.
