# Models

> This guide is inherited from upstream. Model and GPU support has not yet been validated for this KITT Inference fork.

Which GGUF families the engine implements, with which command, and what is limited per model. The [small-model benchmark panel](LOCAL_SMALL_MODELS.md) collects pinned GGUFs and validation scope. Flags are in
[USAGE.md](USAGE.md). Speed tables are in [BENCHMARKS.md](BENCHMARKS.md).

## Architectures

| Model family | `general.architecture` | GPU | Decoding | Notes |
|---|---|---|---|---|
| [Muse Glimmer 1.5](#muse-glimmer-15) | `muse-glimmer` | CPU / CUDA native, experimental matrix offload | sampling / DFlash-2 | text, image, video; experimental |
| Qwen3 | `qwen3`, `qwen3moe` | CUDA or Vulkan with `--gpu`, CPU without it | sampling | |
| Qwen2.5 Coder | `qwen2` | CPU; single-slot CUDA (hardware validation pending) | sampling | Q/K/V projection bias; no per-head QK norm |
| Llama 3.2 Instruct | `llama` | CPU; single-slot CUDA adjacent RoPE (hardware validation pending) | sampling | Llama3 BPE, explicit rotary divisors, embedded Jinja |
| SmolLM3 | `smollm3` | CPU; single-slot CUDA adjacent RoPE (hardware validation pending) | sampling | NoPE every fourth layer, Smaug BPE, embedded Jinja |
| Granite 3.1 MoE | `granitemoe` | CPU; single-slot CUDA (hardware validation pending) | sampling | full-attention MoE, embedding/attention/residual/logit scaling |
| Qwen3-Next | `qwen3next` | same | sampling | |
| [Loyal-6GB](#loyal-6gb) | `qwen35` | CPU / CUDA, Vulkan, HIP (experimental), hybrid matrix offload | sampling | text, XML tools; no built-in MTP |
| Qwen3.5 / Qwen3.6, [Ternary Bonsai 2](#ternary-bonsai-2-2b-and-9b-ptq1_0) | `qwen35`, `qwen35moe` | same | sampling | |
| Qwen3.8-Flash-Next, [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-q5_k_m-395-gb) | `qwen4exp` | same | sampling | pass the first shard |
| [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b) | `minicpm5_moe` | CUDA with `--gpu`, CPU without it | sampling | text; `--mtp 0` |
| [Nanbeige4.3-3B](#nanbeige43-3b) | `nanbeige` | CPU; single-slot CUDA implementation (hardware unqualified) | sampling | 22 shared-weight physical blocks, 44 distinct KV layers |
| [Youtu-LLM-2B](YOUTU_MLA.md) | `deepseek2` (specific dense geometry) | CPU; experimental CUDA MLA/weight offload | sampling | 1.96B, 128K, latent KV F32/F16/Q8; single-slot |
| [Nemotron Cascade-3](NEMOTRON_CASCADE3.md) | `nemotron_h_moe` | CPU; experimental hybrid CUDA weight offload | sampling | 23 Mamba-2, 23 MoE, 6 attention; single-slot |
| [Ouro 1.4B](#ouro-14b) | `ouro` | CPU only | sampling | 24 shared-weight blocks, 4 trained loops, 96 independent K/V slots |
| SenseNova-Loop | `sensenova_loop` | same | sampling | |
| Recursive Flint | `flint` | same | sampling | |
| [Gemma 4](#gemma-4-26b-a4b-ud-q4_k_xl-17-gb) | `gemma4` | opens the GPU itself | greedy only | attention runs on the CPU |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-iq2_xxs-249-gb) | `deepseek41` | CUDA, Vulkan | greedy only | pass the first shard |
| [GLM-5.3-Flash](#glm-53-flash-ud-q2_k_xl-119-gb) | `glm5-next` | CUDA | greedy only | pass the first shard |
| [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb) | `hy_v4_flash` | CUDA or Vulkan | greedy only | pass the first shard |
| [Kolibri 1.1](#kolibri-11-q4_k_m-434-gb) | `kolibri1` | CUDA or Vulkan | greedy only | |
| [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-gb) | `gigachat4` | CUDA, HIP on AMD | greedy only | MTP drafts, Vulkan untested |
| [Inkling 2 Mini](#inkling-2-mini-iq4_nl-176-gb) | `inkling2_loop`, `inkling2` | CUDA or Vulkan | sampling | |
| Raon-1 mini | `raon1` | CUDA or Vulkan | greedy only | |

The rows from Gemma 4 down have their own forward:

- They open the GPU by themselves. `--gpu` is not needed.
- The experts that do not fit in VRAM run on the CPU.
- The chat page of one server loads them like the other models.
- `kitt-inference calibrate` measures their prefill chunk too, except for DeepSeek. See [CALIBRATION.md](CALIBRATION.md).

Every model runs with `chat`, `generate`, `serve` and `bench`. `score` runs the Qwen-family rows, MiniCPM5, Kolibri 1.1,
GigaChat 4 and Inkling 2. `check` is in [USAGE.md](USAGE.md). Image input is in [VISION.md](VISION.md).

VRAM variables of these models:

| Name | Default | What it does |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset | VRAM budget in GB for the weights and the expert cache |
| `STRATA_DS_GPU_FRACTION` | per model | Share of the free VRAM the weights take when no budget is set |
| `STRATA_DS_GPU` | `1` | `0` runs everything on the CPU |

`STRATA_DS_GPU_FRACTION` defaults to 0.9 for Gemma 4, GLM and Inkling 2, and to 0.95 for DeepSeek and GigaChat 4. On
a card with less than 8 GB free it is 0.6 for Inkling 2 and 0.8 for DeepSeek and GigaChat 4. A pair such as
`0.6,0.9` sets both values.

## Ouro 1.4B

Use the pinned [community GGUF](https://huggingface.co/BrandeisPatrick/Ouro-1.4B-GGUF/blob/7f177b067b0bfd2db2b777c0005120b24a9b7f3c/Ouro-1.4B-Q4_K_M.gguf), converted from ByteDance/Ouro-1.4B. It has 895,967,072 bytes and SHA-256 `5151e6a6c398e661f67f254be725700c27242461533ba4d8e4d13e33784fc3fe`.

```sh
kitt-inference check --model Ouro-1.4B-Q4_K_M.gguf
kitt-inference serve --model Ouro-1.4B-Q4_K_M.gguf --ctx 1024 --mtp 0 --addr 127.0.0.1:8080
# Explicit optional F16 CPU KV (half the cache memory):
kitt-inference serve --model Ouro-1.4B-Q4_K_M.gguf --cpu-kv f16 --ctx 1024 --mtp 0 --addr 127.0.0.1:8080
```

Fixed-depth CPU only. Four trained passes reuse weights but never share K/V slots between passes. Default F32 cache is 1.5 MiB per token (6 GiB at 4096); explicit `--cpu-kv f16` halves it to 0.75 MiB/token (3 GiB at 4096). F16 matched the same greedy/ranked IDs on the two pinned tests, max log-probability error 0.001349; other precisions are not qualified. Use 512–1024 context on low-RAM systems. The engine bounds the context and rejects insufficient RAM before generation. GPU, vision, external drafts/LoRA and adaptive exits are unqualified. Native F32 CPU matched four raw greedy continuation IDs and all 20 ranked top-five IDs against an independent complete NumPy graph on this exact quantization; maximum log-probability error 0.000234. All 19 official tokenizer cases passed. This is limited reference evidence, not coding benchmarks or a speed claim. The GGUF omits the officially trained gate; arbitrary dynamic loop counts are deliberately rejected. See [qualification notes](OURO_CANDIDATE.md).

## Nanbeige4.3-3B

Use the official [GGUF repository](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF). The
recommended initial test checkpoint for a 6 GiB device is
`Nanbeige4.3-3B-Q4_K_M.gguf` (2,793,675,360 bytes; publisher SHA-256
`13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8`).
The BF16, Q6_K and Q8_0 files are larger. Start with a 4096-token context and explicit
model selection rather than reserving the model's entire training context of 524288.

```sh
kitt-inference serve --model Nanbeige4.3-3B-Q4_K_M.gguf --fast-cpu --ctx 4096 --mtp 0 --addr 127.0.0.1:8080
# GPU path (validate on your hardware):
kitt-inference serve --model Nanbeige4.3-3B-Q4_K_M.gguf --gpu --backend cuda --ctx 4096 --chunk 256 --vram-margin 512 --mtp 0 --addr 127.0.0.1:8080
```

Native execution follows the model's `nanbeige.num_loops` and `skip_loop_final_norm`
metadata. Every loop reuses its physical block weights but has independent causal K/V;
the model's output RMSNorm also runs between loops when prescribed. Its 48 query heads
are wider than the residual and attend eight key/value heads. No Q/K RMSNorm or query
gate is inserted. The GGUF's scored SentencePiece tokenizer and embedded chat template
are used automatically (XML tool calls and the model's thinking controls).
Single-slot CPU/GPU text generation only; split GPU/RPC, LoRA and external draft
models are rejected rather than silently changing execution. GPU hardware parity and
performance are not established by synthetic CPU tests; tune and verify on the
actual device before relying on longer contexts.

## Muse Glimmer 1.5

Use the official [Meta Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), file
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`. The runtime automatically selects the embedded Muse Spark Open
chat template and tokenizer.

```sh
kitt-inference serve --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --fast-cpu --ctx 8192 --addr 127.0.0.1:8080
# Experimental GPU weight offload (e.g. an RTX 2060):
kitt-inference serve --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --gpu --backend cuda --vram-margin 512 --ctx 8192 --addr 127.0.0.1:8080
```

The model is dense. Native Rust target inference implements Q/K norms, local RoPE / global
NoPE attention, a separate attention gate, pre/post RMS norms, SwiGLU and scaled/softcapped
logits. CPU/hybrid KV supports independent F16, Q8 and Q4 caches (one scale per head for
quantized storage); local rows are circular. The reference library's default State remains F32.
For example, `--k q8 --v q4` reduces host KV use. A full CUDA path is attempted when the
weights fit; otherwise the runtime can keep matrices in VRAM and run the remaining
forward on CPU. On a single CUDA device, the hybrid path can also stage quantized weights
from RAM in a reusable GPU buffer and use 128-token prefill batches. CPU attention
processes heads in parallel at 128 cached positions or more. Vulkan/HIP use the hybrid
path for Muse.

### DFlash-2 (experimental)
With the exact official companion next to the target, or with an explicit path:

```sh
kitt-inference serve --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --gpu --backend cuda \
  --draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mtp 15 --ctx 8192
```

The draft requires a single CUDA device with room for target weights, draft, KV and scratch.
An explicitly requested draft fails if it cannot run; an automatically discovered one may
be disabled when falling back to hybrid mode. The existing DFlash-2 verifier checks draft
tokens against the target. Drafts are suspended for image/video requests.

### Images and videos (experimental)
Use the matching 1.5 projector `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` with `--mmproj`.
The perception encoder implements paired temporal patch embeddings, learned resized
positions, window and full attention, 2D RoPE and channel-major pixel shuffle, with video
spatial pooling and model-specific media markers. Video input uses ffmpeg/ffprobe. GPU
vision reuses the existing vision kernels, with CPU fallback.

The chat endpoint recognizes reasoning effort `low`, `medium`, `high`, `xhigh`
(off/none maps to low). Muse ATEM calls are normalized to JSON and tool IDs stay in Jinja
history. Grammar, forced reasoning budgets, RPC and parallel slots are not enabled.

Validation: synthetic target with independent CPU scalar logits, CPU prefill/decode
parity, KV rollover and compression, and official metadata/tokenizer/template. Projector
and DFlash-2 integration are experimental: full real-weight generation, real GPU
numerical parity and acceptance-rate/throughput measurements still require hardware.

Optional metadata-only tests:
```sh
KITT_MUSE_METADATA_GGUF=/path/to/target.gguf \
KITT_MUSE_DRAFT_HEADER=/path/to/draft.gguf \
KITT_MUSE_PROJECTOR_HEADER=/path/to/mmproj.gguf \
cargo test --locked --test muse_glimmer
```

## GGUF types

| Group | Types |
|---|---|
| Float | F32, F16, BF16, F8_E4M3 |
| Legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL |
| Low-bit and ternary | Q1_0, Q2_0, PQ2_0, TQ1_0, TQ2_0, PTQ1_0 |
| FP4 | MXFP4, NVFP4 |
| Trellis types of agentionai's llama.cpp fork | TQ2_T, TQK6, TQK7 |

The Gyro files of agentionai load too. Their names say TQ1_0 and TQ2_0, but the experts are stored in the trellis
types.

- `Gyro-S-TQ1_0` (TQK6, TQK7) is tested on CPU, CUDA and Vulkan. `Qwen3.8-Flash-Next-Gyro-S-TQ1_0` is a 58 GB file.
- `Gyro-M-TQ2_0` (TQ2_T) has the same layout but was not run here.
- Gyro-L (TQP5 to TQP7) is not supported yet.

## MiniCPM5-15B-A2.5B

Download a GGUF from [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) and start, for example:

```bash
kitt-inference serve --gpu --backend cuda --model MiniCPM5-15B-A2.5B-Q4_K_M.gguf --ctx 8192 --mtp 0
```

The current MiniCPM5 GPU implementation requires CUDA; Vulkan and HIP are not implemented for this architecture.
The model is text-only. The server processes each slot's prompt separately and interleaves individual decode steps. Speculative
decoding (MTP, n-grams or the separate DSpark draft model) is not implemented for MiniCPM5. For split GGUFs, pass the
first shard.

## Qwen models

```bash
kitt-inference chat --gpu --model <file>.gguf
```

Decode is greedy "The capital of France is" with `--gpu` (CUDA / Vulkan, second run) on an RTX 3060 12 GB with a
Ryzen 5 7600X and 32 GB RAM.

| Model | Types | Decode |
|---|---|---|
| Qwen3.5-2B (fine-tune) Q4_K_M | Q4_K, Q6_K, ... | 208 / 208 tok/s |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | Q4_K, Q6_K | 104 / 110 tok/s |
| Qwen3.5-9B Q5_K_S | Q5_K, Q6_K, Q8_0 | 51 / 53 tok/s |
| Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL | Q2_K to Q6_K | 114 / 123 tok/s |
| Qwen3.8-27B UD-IQ3_XXS (dense, 10.8 GB on GPU) | IQ1_S to IQ4_XS, Q2_K to Q8_0 | 20.6 / 20.5 tok/s |
| Qwen3.6-35B-A3B UD-IQ4_XS (57% of experts fit in VRAM) | IQ3_S, IQ4_XS, Q6_K, Q8_0 | 94 / 96 tok/s |
| Qwen3-Next-80B-A3B-Instruct UD-IQ1_S (most experts on the CPU) | IQ1_S to IQ4_NL, Q4_K to Q8_0, BF16 | 92 / 90 tok/s |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (64 GB in two files, pass the `-00001-of-00002` one; 18% of experts fit in VRAM, and with 32 GB RAM the rest are partly read from disk) | Q2_0, IQ1_M to IQ4_XS, Q6_K, Q8_0, F16, BF16 | 22 / 20 tok/s |

## Qwen4-35B-A3B (UD-Q5_K_M, 39.5 GB)

```bash
kitt-inference chat --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
kitt-inference serve --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --parallel 4 --ctx 16384
```

- Pass the `-00001-of-00002` file. The second shard holds the 14.3 GiB n-gram table, which stays in RAM.
- The file does not fit in 12 GB of VRAM. The most used experts stay on the card. The rest run on the CPU.
- `--mtp N` drafts N tokens a step with the MTP layer of the file. See [USAGE.md](USAGE.md).
- `serve --parallel N` works.
- Splitting the layers over two GPUs is in the code but was not run on two cards.

A request's `reasoning_effort` sets the thinking level of the chat template:

| `reasoning_effort` | Level in the prompt |
|---|---|
| `xhigh`, `max` | `xhigh` |
| `high`, `medium` | `high` |
| `low`, `minimal` | `low` |
| `off`, `none` | `off`, thinking is off |
| any other value | ignored |

- Without a level, thinking on renders `high`. Thinking off (`--think false`, `enable_thinking: false`) renders `off`.
- When the level and `enable_thinking` contradict each other, thinking is off.

Quality: same top token as llama.cpp (1579b02) at 618 (CPU), 615 (CUDA) and 618 (Vulkan) of 640 steps. llama.cpp
agrees with itself at 613 of 640. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Loyal-6GB

Official [LoyalAI/loyal-6gb](https://huggingface.co/LoyalAI/loyal-6gb), a 26.9B dense Qwen3.8 model
with 48 recurrent and 16 full-attention blocks. The 6.16 GB GGUF has TQ1_0 folded trunk
weights, Q2_K embeddings and a Q3_K vocabulary head. Its `explicit-post` Hadamard input
transform applies the signs **after** the normalized transform; the embedding and head
are plain. KITT reads the manifest and does not require a patched llama.cpp or
an expanded BF16 copy. The stale nextn metadata is ignored when the draft is absent.

```sh
# CPU, start with a conservative context length
kitt-inference serve --model loyal-6gb.gguf --fast-cpu --ctx 4096 --k q8 --v q4 --mtp 0 \
  --temp 1.0 --top-k 20 --top-p 0.95 --min-p 0 --presence-penalty 1.5
# CUDA with automatic mapped weights and hybrid fallback
kitt-inference serve --model loyal-6gb.gguf --gpu --backend cuda --vram-margin 512 \
  --ctx 4096 --k q8 --v q4 --mtp 0 --presence-penalty 1.5
```

The embedded Jinja template is selected automatically; it uses Qwen XML tool calls and
supports the normal reasoning and OpenAI-compatible chat paths. The recommended presence
penalty can be lowered for coding or exact repeated identifiers. Start at 4K context on
6 GB VRAM: the 262144-token maximum does not imply that its KV/recurrent state fits.
On a single CUDA GPU, native forward can read up to 1.5 GiB of FFN weights from pinned
host RAM when VRAM is tight. The budget follows available RAM and the configured RAM limit.
If native forward cannot load, hybrid matrix offload keeps recurrence, attention and
independently compressed KV on CPU.
It supports one sequence, without RPC or speculative decoding.

Validation: the CPU reference test compares true TQ1_0 matrices with independently unfolded
F32 weights, including grouped recurrent heads, unrotated embeddings/head, decode and prefill.
The official header/tokenizer/template can be tested without generating from the model:

```sh
KITT_LOYAL_HEADER=/path/to/loyal-6gb.gguf cargo test --locked --test loyal
cargo test --locked --test kernels hadamard_matches_matrix_product -- --nocapture
```

Full real-weight generation, CUDA/Vulkan/HIP execution and throughput must be measured on
the target hardware. No speedup is guaranteed. Use the same prompt, context, model and
sampling parameters when comparing to the reference runtime.

```sh
# Reproducible CPU and CUDA benchmark (warm runs, JSON output)
kitt-inference bench --model loyal-6gb.gguf --fast-cpu --ctx 4096 --k q8 --v q4 \
  --mtp 0 --pp 128,512 --tg 64 --reps 3 --json-out loyal-cpu.json
kitt-inference bench --model loyal-6gb.gguf --gpu --backend cuda --vram-margin 512 \
  --ctx 4096 --k q8 --v q4 --mtp 0 --pp 128,512 --tg 64 --reps 3 --json-out loyal-cuda.json
```

## Ternary Bonsai 2 (2B and 9B, PTQ1_0)

```bash
kitt-inference chat --model Ternary-Bonsai-2-9B-PTQ1_0.gguf --gpu
```

- PrismML's files: `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (429 MB) and `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (2.0 GB).
- They are Qwen3.5 dense models (`qwen35`) with every weight in PTQ1_0, 1.75 bits a weight.
- The Q2_0 files of the same models load too.

Quality: llama.cpp does not read PTQ1_0, so the reference is llama.cpp (GigaChat 4 branch at 0541e50e2) on the Q2_0
file. The PTQ1_0 file gives the same top token at 637 of 640 steps (99.5%), 2B and 9B, CUDA and Vulkan.

## Gemma 4 (26B-A4B UD-Q4_K_XL, 17 GB)

```bash
kitt-inference chat --model <file>.gguf
```

- `--kv`, `--chunk`, `--parallel` and `--cache-ram` have no effect.
- Decoding is greedy.
- Image input needs `--mmproj`. See [VISION.md](VISION.md).

Speed on the reference machine (RTX 3060 12 GB), a 595-token prompt and 64 reply tokens, warm page cache: prefill
109-114 tok/s, decode 34 ms/token (29 tok/s). llama.cpp was not run here. A user report has it well ahead on an RTX
4070 SUPER.

## Kolibri 1.1 (Q4_K_M, 43.4 GB)

The file is [Aleph-Alpha/Kolibri-1.1-GGUF](https://huggingface.co/Aleph-Alpha/Kolibri-1.1-GGUF).

```bash
kitt-inference chat --model Kolibri-1.1-Q4_K_M.gguf
kitt-inference serve --model Kolibri-1.1-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- The GPU is CUDA when an NVIDIA card and driver are present, Vulkan otherwise. `--backend vulkan` or `--backend cuda`
  picks one.
- `--think` sets the "Reasoning effort" system section of the chat template.
- Decoding is greedy. The model's thinking arrives inside `content`.
- The file is larger than 30 GB RAM and 12 GB VRAM together. The experts that are not on the card are then read
  from the drive, and the first request after a start is slower.
- Vulkan was run on the RTX 3060 only, not on an AMD or Intel card.
- On Vulkan, one attention kernel needs about 35 KB of workgroup shared memory. On a card with a smaller limit that
  attention runs on the CPU.

Quality: same top token as llama.cpp at 45, 46, 44 and 46 of 48 steps after prompts of 2k, 3.8k, 16k and 32k tokens.
Two llama.cpp runs of the same file agree with each other at 40-45 of 48. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## GigaChat 4 (37B-A4B Q4_K_M, 23 GB)

The file is [ai-sage/GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B).

```bash
kitt-inference chat --model GigaChat4-37B-A4B-Q4_K_M.gguf
kitt-inference serve --model GigaChat4-37B-A4B-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- `--mtp 1` drafts one token a step with the MTP layer of the file. It is off by default.
- Thinking is on by default and arrives as `reasoning_content`. `--think false` gives an empty think block. So do
  `"think": false` and `"reasoning_effort": "none"` in a request.
- On an AMD card (`--backend hip`) cap the expert cache, for example `STRATA_DS_GPU_EXPERTS=4`, or it fills a 16 GB
  card. See [HIP.md](HIP.md).
- `serve` runs one untimed 512-token prefill at load (`warm-up: ... s` in the log), 10 to 17 s from a cold page
  cache. A request during it waits. `KITT_INFERENCE_WARMUP=0` skips it, but the first request then prefilled at 33 tok/s
  instead of 180 to 231.

Limits:

- Decoding is greedy.
- Only CUDA was run (RTX 3060). The Vulkan path is untested.
- MTP drafts need the GPU and no grammar. At a near tie the output with `--mtp 1` can differ from a run without it.
- The model scores every earlier key, so the cost of a token grows with the context.

Quality: same top token as llama.cpp at 625 of 640 steps (97.7%). Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## DeepSeek-V4.1-Flash (IQ2_XXS, 249 GB)

```bash
M=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
kitt-inference chat     --model $M [--think]
kitt-inference generate --model $M --prompt "The capital of France is" -n 64
kitt-inference serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Pass the first shard. The others are found next to it.
- For images use the 1214 release and its [deepseek41v projector](VISION.md).
- `KITT_INFERENCE_WARMUP=0` skips the 512-token server warm-up. The first request will start with a cold expert cache.
- Use `--backend vulkan --device 0,1` for two AMD cards. CUDA uses all visible devices by default.
- Set `STRATA_DS_PROF=1` to see each card's weight usage, attention layer count and expert cache hits and uploads.
  Token embeddings and the Engram lookup table stay in the memory-mapped GGUF.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_DS_CTX` lowers it.
  It was checked against llama.cpp only up to a 1425-token prompt.
- Tool calls work in `serve`, but this path was not run against the model itself.
- The experts that miss VRAM are read from the GGUF, so decode speed moves with the page cache. See
  [BENCHMARKS.md](BENCHMARKS.md).

## GLM-5.3-Flash (UD-Q2_K_XL, 119 GB)

```bash
M=GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf
kitt-inference chat     --model $M
kitt-inference generate --model $M --prompt "The capital of France is" -n 64
kitt-inference serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Pass the first shard.
- It needs a CUDA card. The weights take 90% of free VRAM, about 10 GB on a 12 GB card.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_GLM_CTX` lowers it.
  The KV cache grows with the text, so RAM is the real bound.
- Long prompts were checked against llama.cpp up to 3.6k tokens.
- Short prompts cost more per token. The experts are read from the SSD once per 512-token chunk.
- Tool calls work in `serve`. The NextN/MTP layer is unused.
- The reasoning text comes back in `content` before `</think>`.

Quality: fed llama.cpp's own 64 tokens per prompt, the GPU path picks the same top token on 188 of 192 steps.
Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Hy4-flash (IQ2_S/IQ2_XXS, 85 GB)

```bash
M=Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf
kitt-inference chat     --model $M
kitt-inference generate --model $M --prompt "The capital of France is" -n 64
kitt-inference serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Pass the first shard.

| Flag or variable | What it does |
|---|---|
| `--backend vulkan`, `--backend cuda` | Picks the GPU backend. Default: CUDA with an NVIDIA card and driver, Vulkan otherwise (AMD, Intel) |
| `--device 0,1` | Spreads the expert cache over several cards |
| `--fixed-experts` | Sends every expert to the GPU. Slower here, but the same text on every run |
| `STRATA_DS_GPU=0` | Runs everything on the CPU |
| `STRATA_PRELOAD=0` | Turns off the background read of the files into the page cache |

The background read starts only when the files fit in RAM with 4 GiB to spare.

Limits:

- Decoding is greedy.
- Prompt plus reply is limited to `--ctx`. The default is the model's trained context, or 32768 when the file does
  not say.
- Without `--fixed-experts` the greedy text can differ from run to run at near-ties.
- The greedy text can leave llama.cpp's with this IQ2 quant. The first greedy token matches.
- Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only), more than one card, and a
  machine whose RAM holds the whole model.

Speed on an RTX 3060 12 GB with 30 GB RAM and a Ryzen 5 7600X, `bench --pp 16,128,512 --tg 32 --reps 2`, warm page
cache:

| Backend | Prefill 16 / 128 / 512 tokens (tok/s) | Decode (tok/s) |
|---|---|---|
| CUDA | 3.0 / 8.7 / 18.1 | 4.3 / 5.1 / 4.5 |
| Vulkan (same card) | 1.3 / 8.5 / 13.5 | 2.0 / 3.6 / 3.7 |
| CPU only (`STRATA_DS_GPU=0`) | 2.5 / 3.0 / 4.1 | 2.4 / 2.2 / 1.7 |

- A 20,000-token prompt (`bench --prompt-file F --pp 20000 --tg 64 --reps 1`, one run each) prefilled at 11.6 tok/s on
  CUDA and 10.6 tok/s on Vulkan. The 64 tokens after it decoded at 3.3 and 1.9 tok/s.
- llama.cpp (CPU-only build of pull request #32517) decoded at 0.28 tok/s on the same machine, one run.

## Inkling 2 Mini (IQ4_NL, 17.6 GB)

For lighter pinned variants, CPU F16/Q8 cache, auto context and Neutrino-2 format limitations, see [Neutrino-2 and Inkling 2 Mini](NEUTRINO2.md).

```bash
M=Inkling-2-Mini-IQ4_NL.gguf
kitt-inference chat     --model $M
kitt-inference generate --model $M --prompt "The capital of France is" -n 64
kitt-inference serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Unsloth's quants from `unsloth/Inkling-2-Mini-GGUF` load too:

- The files in the `Mainline_Support` folder (`inkling2_loop`, NVFP4 experts).
- The files at the top of that repo (`inkling2`, the tensor layout of llama.cpp PR #32695).
- If a file is named `.gguf_file`, rename it to `.gguf` so the chat page lists it.

The backend and expert options are those of [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb): `--backend`,
`STRATA_DS_GPU=0` and `--fixed-experts`.

Limits:

- Prompt plus reply is limited to `--ctx`. The default is the model's trained context.
- Image input through `--mmproj` was not checked on the reference machine.
- Without `--fixed-experts` the greedy text can differ from run to run at near-ties.
- Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only) and more than one card.

Quality: same top token as llama.cpp c622f62 at 24 of 24 steps on a short prompt. At most one of 48 differs on a
prompt of several hundred tokens, on CPU, CUDA and Vulkan. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Test and tuning switches

| Name | What it does |
|---|---|
| `STRATA_DS_CHUNK` | Prompt chunk in tokens: default 1024 for Hy4-flash, Kolibri 1.1 and GigaChat 4, 512 for DeepSeek. Inkling 2: 2048 on one card, 512 on several |
| `STRATA_GLM_CHUNK` | Prompt chunk for GLM, default 512 |
| `STRATA_G4_CHUNK` | Prompt chunk for Gemma 4, default 256. 1 is token by token |
| `STRATA_G4_PROF` | `1` prints the prefill and decode times of Gemma 4 |
| `STRATA_DS_PROF` | `1` prints prefill timings |
| `STRATA_DS_CPU_SHARE` | Share of the missed experts that the CPU takes. 0 sends every expert to the GPU |
| `STRATA_FIXED_EXPERTS` | Same as `--fixed-experts` |
| `STRATA_DS_DEVICE` | `0` runs a decoded token of Inkling 2 on the host |
| `STRATA_DS_LFU`, `STRATA_DS_NOEVICT` | Expert cache policy. Nothing measurable changed on Hy4-flash |
| `STRATA_KOL_CPU_ATTN` | `1` keeps the attention of a Kolibri 1.1 prompt chunk on the CPU |
| `STRATA_GIGA_CPU_ATTN` | `1` runs the attention and the indexer of GigaChat 4 on the CPU |
| `STRATA_Q4K_X8` | `0` turns off the 8-row CPU kernels for Q4_K and Q6_K experts |
| `KITT_CPU_IQ4XS_PACKED` | Experimental: `1` enables pair-packed AVX2 IQ4_XS dense matvec when the selected CPU kernel is AVX2 and at least 32 rows are present. Preserves the original weight representation and exact AVX2 reduction; off by default pending representative hardware benchmarks. |
| `STRATA_NO_PAGEOUT` | `1` keeps uploaded experts in the page cache |
| `STRATA_BENCH_LAYER` | Layer of the ignored test `gemm_expert_throughput` in `tests/kernels.rs` |
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Files for `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` and `tests/inkling2_forward.rs` |
