# NVIDIA Nemotron-Labs Cascade-3 support

The native Rust implementation targets the exact `nemotron_h_moe` GGUF geometry of
[NVIDIA Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B).
The [original configuration](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/config.json)
specifies 52 blocks (23 Mamba-2, 23 MoE, 6 attention), 128 routed experts with six selected
per token, one shared expert, 32 query heads with two KV heads, a 131,072-token
vocabulary and a trained maximum of 1,048,576 tokens. The CPU path follows the
exact recurrent/convolutional state, grouped RMS normalization, NoPE and ReLU²
expert projections; it does not reinterpret Mamba as DeltaNet or change the
trained layer pattern. GGUF metadata and tensor naming were checked against the
actual 401-tensor header and the llama.cpp Nemotron-H implementation.

## Downloads

The community NetProjects GGUF revision
[`43f4c8cdeef43868b13768e6d35d8954799f669f`](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/tree/43f4c8cdeef43868b13768e6d35d8954799f669f)
includes the tokenizer's corrected no-automatic-BOS behavior. Exact byte counts and
SHA-256 are in [model-panel.tsv](../tools/model-panel.tsv).

| Variant | Weight bytes | Suggested use |
|---|---:|---|
| LayerFit-Q2_0 | 9,715,461,248 | memory-constrained smoke testing; quality is reduced |
| LayerFit-Q2_0_M | 13,846,293,632 | better quality/size balance if RAM allows |
| LayerFit-IQ4_NL | 17,977,126,016 | higher fidelity if RAM allows |

The full Q2_0 file was downloaded and its SHA-256 verified; other files have pinned
publisher checksums but are not downloaded or independently qualified here. Small
active parameter count does not reduce the stored weight count to 3B. The weights
and sample chat template have their own OpenMDW-1.1 license; see NOTICE.md.

## Runtime

```sh
kitt-inference check --model FILE.gguf
kitt-inference serve --model FILE.gguf --ctx auto --mtp 0 --addr 127.0.0.1:8080
# Optional existing quantized CPU kernels, with activation quantization:
kitt-inference serve --model FILE.gguf --fast-cpu --ctx auto --mtp 0 --addr 127.0.0.1:8080
# Experimental hybrid CUDA weight residency, not GPU-qualified:
KITT_INFERENCE_EXPERIMENTAL_NEMOTRON_CUDA=1 \
  kitt-inference serve --model FILE.gguf --gpu --backend cuda --ctx auto --vram-margin 512 --mtp 0 --addr 127.0.0.1:8080
```

The loader validates the layer pattern, dimensions, types, normalized router,
and tokenizer before use. The host keeps all Mamba and attention KV state
resident; CUDA optionally offloads eligible projections/experts, preserving a
minimum 512 MiB VRAM margin plus driver reserve. Matrices not resident use CPU
kernels; an actual CUDA error fails rather than silently switching backends.
The mapped model remains pageable. The RAM planner reserves common weights,
twice the active routed expert working set, recurrent bytes, scratch and KV
capacity. It does not promise residency of every inactive expert or speed under
memory pressure. KV uses F32: 12 KiB per context token across six attention
layers (12 GiB at the full trained context), plus about 48 MiB of fixed Mamba
state. The model's trained limit is never a RAM-fit guarantee.

The first implementation is single-slot, fresh-state per request. It supports
text generation and the model's embedded ChatML/XML tool template, thinking
and explicit history-reasoning truncation. It has no cross-request recurrence
snapshot or rewind, multi-sequence/draft/LoRA/vision support, quantized CPU KV,
or qualified Vulkan/HIP path. Unsupported flags fail explicitly. Do not claim
GPU speed or parity without testing a physical device.

## Qualification (0.2.10)

- Pinned Q2_0 GGUF (9,715,461,248 bytes, SHA-256
  `8cfd526dff05fc92827df6ac136c36b5b8e9569e6f0e1a4601b4c183b2a51c8d`):
  full file checksum and native `check` passed.
- Independent CPU oracle: llama.cpp b13368, commit 7b923e60a, F32 KV,
  no flash attention and no repack. Native CPU agreed on all three prompt
  tokenizations and 6/6 teacher-forced top-one IDs across math, code and
  Portuguese. 25/30 ranked top-five IDs agreed in position, 29/30 occurred in
  both top-five sets, with maximum absolute log-probability difference
  0.338390 on common IDs. This is a small correctness fixture, not universal
  logit parity or a measure of the model's coding ability.
- Native CPU HTTP smoke with explicit `--fast-cpu`: a real JSON Schema object
  `{"ok": true}` and a real grammar-constrained streamed `OK` with terminal
  `[DONE]`. The two very short outputs gave 3.62 and 6.08 native tok/s
  respectively on the cloud CPU; these are not sustained throughput or RTX 2060
  measurements.
- With `--ctx auto --max-ram 4096`, the native CPU server loaded and advertised
  106,675 context tokens consistently in `/props`, `/v1/status` and
  `/v1/models`, against the trained 1,048,576. It reported six host KV layers
  and no GPU KV/mapped host weights. This measures startup/context planning,
  not a 106k-token generation or peak-RAM benchmark. A 512 MiB cap and
  an unapproved experimental GPU path fail closed.
- 1,027 Rust tests passed, 40 ignored across 64 targets; the actual checkpoint
  reference test was run separately and passed. Portable x86-64 all-target
  check with warnings denied and five Linux installer tests passed.

The exact GGUF is a standard llama.cpp-layout conversion. Ollama's historical
model-specific GGUF layout can require metadata/tensor migration; see
[Ollama's compatibility migrator](https://github.com/ollama/ollama/blob/main/compatmigrate/nemotron_h_moe.go).
Do not treat an arbitrary Ollama blob as interchangeable with this pinned model.
