# Small-model panel for KITT

Goal: **verified coding tasks/minute per GB of VRAM/RAM**, not merely tokens/s. Start with ctx 4096, one slot, a 512 MiB VRAM margin, and the same prompt, model, quantization and hardware. Compare cold/warm TTFT, prefill, native decode, peak memory, successful coding tasks, model calls, tool failures and wall-clock time. A supported architecture is not proof that every checkpoint, quantization or physical GPU is qualified.

The exact checkpoint bytes, repository revision and LFS SHA-256 are recorded in [model-panel.tsv](../tools/model-panel.tsv); they were checked against the Hugging Face API, not all downloaded. Sizes below are decimal GB of weights only.

| Alias | Model (quantization) | GB | Architecture/status |
|---|---|---:|---|
| qwen35-0.8b | [Qwen3.5-0.8B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/blob/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf) | 0.53 | qwen35; existing path |
| qwen35-2b | [Qwen3.5-2B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/blob/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf) | 1.28 | qwen35; existing path |
| qwen35-4b | [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/blob/8d43d974efc48399cb58957ad49c8b26bf5a109c/Qwen3.5-4B-Q4_K_M.gguf) | 3.03 | qwen35; existing path |
| qwen35-9b-q3 | [Qwen3.5-9B-Q3_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q3_K_M.gguf) | 4.67 | qwen35; existing path, capacity unqualified |
| qwen35-9b-q4 | [Qwen3.5-9B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/blob/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf) | 5.68 | qwen35; RAM/VRAM pressure likely on 6 GB |
| qwen25-coder-0.5b | [qwen2.5-coder-0.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/blob/ebb2015119c907b064c512bf053e945850b5875f/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf) | 0.49 | qwen2; real CPU reference qualified (near-tie deviation) |
| qwen25-coder-1.5b | [qwen2.5-coder-1.5b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/blob/f86cb2c1fa58255f8052cc32aeede1b7482d4361/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf) | 1.12 | qwen2; new, header verified |
| qwen25-coder-7b | [qwen2.5-coder-7b-instruct-q4_k_m.gguf](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/blob/13fb94bfda8c8cf22497dc57b78f391a9acb426a/qwen2.5-coder-7b-instruct-q4_k_m.gguf) | 4.68 | qwen2; new, header verified |
| nanbeige-3b | [Nanbeige4.3-3B-Q4_K_M.gguf](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/blob/fe50591c889c2beeb957f0bc39a9bec23783846f/Nanbeige4.3-3B-Q4_K_M.gguf) | 2.79 | nanbeige; real CPU reference qualified, 22 physical × 2 loops, not adaptive |
| youtu-2b-q4 | [Youtu-LLM-2B.Q4_K_M.gguf](https://huggingface.co/mradermacher/Youtu-LLM-2B-GGUF/blob/7ed9dd15ff15523ac42e0d5ad33e23e4a6c54318/Youtu-LLM-2B.Q4_K_M.gguf) | 1.23 | dense MLA; see [qualification](YOUTU_MLA.md) |
| youtu-2b-q8 | [Youtu-LLM-2B-Q8_0.gguf](https://huggingface.co/tencent/Youtu-LLM-2B/blob/4465ef1752434c10be07a245a35e994dea2f82c6/Youtu-LLM-2B-Q8_0.gguf) | 2.09 | dense MLA; official GGUF; see [qualification](YOUTU_MLA.md) |
| youtu-2b-f16 | [Youtu-LLM-2B-F16.gguf](https://huggingface.co/tencent/Youtu-LLM-2B/blob/4465ef1752434c10be07a245a35e994dea2f82c6/Youtu-LLM-2B-F16.gguf) | 3.93 | official high-precision MLA reference |
| ouro-1.4b | [Ouro-1.4B-Q4_K_M.gguf](https://huggingface.co/BrandeisPatrick/Ouro-1.4B-GGUF/blob/7f177b067b0bfd2db2b777c0005120b24a9b7f3c/Ouro-1.4B-Q4_K_M.gguf) | 0.90 | ouro; CPU fixed-depth 24 × 4, real reference qualified (F32 default/F16 opt-in); start ctx 512–1024 |
| llama32-1b | [Llama-3.2-1B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/blob/067b946cf014b7c697f3654f621d577a3e3afd1c/Llama-3.2-1B-Instruct-Q4_K_M.gguf) | 0.81 | llama; real CPU reference qualified (near-tie deviation) |
| llama32-3b | [Llama-3.2-3B-Instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/5ab33fa94d1d04e903623ae72c95d1696f09f9e8/Llama-3.2-3B-Instruct-Q4_K_M.gguf) | 2.02 | llama; new, header verified |
| smollm3-3b | [SmolLM3-Q4_K_M.gguf](https://huggingface.co/ggml-org/SmolLM3-3B-GGUF/blob/4965cb60b150737b68a0408c36aeefb65078f894/SmolLM3-Q4_K_M.gguf) | 1.92 | smollm3; real CPU reference qualified, NoPE every fourth layer |
| granite-moe-1b | [granite-3.1-1b-a400m-instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/blob/940d2e1f9f65330615c7c8e980e6c5ac73d3360c/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf) | 0.82 | granitemoe; real CPU reference qualified, 1B total / 0.4B active |
| granite-moe-3b | [granite-3.1-3b-a800m-instruct-Q4_K_M.gguf](https://huggingface.co/bartowski/granite-3.1-3b-a800m-instruct-GGUF/blob/be9a36f042806cb586bc65556c527079782b78e0/granite-3.1-3b-a800m-instruct-Q4_K_M.gguf) | 2.02 | granitemoe; 3B total / 0.8B active |
| qwen3-4b-2507 | [Qwen3-4B-Instruct-2507-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/blob/a06e946bb6b655725eafa393f4a9745d460374c9/Qwen3-4B-Instruct-2507-Q4_K_M.gguf) | 2.50 | qwen3; existing path |
| minicpm5-moe | [MiniCPM5-15B-A2.5B-Q4_K_M.gguf](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/blob/b88a7997e986940c7c55bb6f584ff73d2322ae66/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) | 9.12 | minicpm5_moe; 15B total / 2.5B active, requires host memory |
| sensenova-loop-9b | [SenseNova-Loop-9B-Q4_K_M.gguf](https://huggingface.co/sensenova/SenseNova-Loop-9B-GGUF/blob/921744aac9f0f2d4b55908b2e06def8056236867/SenseNova-Loop-9B-Q4_K_M.gguf) | 5.82 | sensenova_loop; existing, capacity unqualified |

For larger MoE models with small active sets, the pinned Cascade-3 candidates (30B total / 3B active) are described in [NEMOTRON_CASCADE3.md](NEMOTRON_CASCADE3.md): 9.72 GB Q2_0, 13.85 GB mixed Q2_0_M and 17.98 GB IQ4_NL. They are not 3 GB models.

Llama checkpoints use the [Llama 3.2 license](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/blob/main/LICENSE.txt); consult model-specific terms, particularly commercial conditions. Weights are not bundled with KITT.

For constrained hardware, start with Qwen3.5 0.8B/2B, Qwen2.5-Coder 0.5B/1.5B, Llama 3.2 1B, Granite 1B MoE and Nanbeige. A MoE with small **active** count still needs storage for all experts. The existing Muse Glimmer model is a 30B family with 15.69 GB Q4 weights; it is not a 6 GB all-VRAM model.

## CPU reference qualification (0.2.8)

Compared with an independent llama.cpp b13665 CPU reference using pinned Q4_K_M weights, greedy generation and matching token IDs. Nanbeige: 4/4 greedy IDs, selected log-probability drift ≤0.070. SmolLM3: 12/12 over math, Python and Portuguese, drift ≤0.026. Both also generated exact GBNF and JSON Schema objects through the HTTP chat endpoint. Qwen2.5-Coder 0.5B: 11/12 greedy IDs across two prompts (the differing final token was a near tie; teacher-forced reference also selected the native alternative). Llama 3.2 1B: 11/12 teacher-forced IDs, 6/6 on code, tokenization and both GBNF/JSON Schema passed; a low-margin continuation differed on both fast and scalar CPU. Granite 3.1 MoE 1B/A400M: 24/24 raw greedy IDs across three prompts, multilingual tokenization and native chat/JSON Schema passed. These four newly qualified CPU paths advertise their validated structured output capability; CUDA remains conservative. This qualification is limited to the tested prompts; it is not universal logit or token parity.

## Native speed and actual coding tasks

For a loaded model (stop any other GPU server first):

```sh
kitt-inference bench --model FILE.gguf --gpu --backend cuda --ctx 4096 --chunk 512   --vram-margin 512 --pp 128,1024 --tg 64 --reps 3 --mtp 0 --json-out model-bench.json
```

Use `--fast-cpu` instead of GPU options for a separate CPU comparison. Do not treat a failed allocation as a speed result, and do not change precision or context when comparing placement. Native CUDA kernels in the new families are hardware-unqualified; use a real RTX 2060 for CUDA parity and performance.

For trustworthy agent performance, use the Agent CLI `benchmarks/small_model_e2e.py` against a local already-ready endpoint, same model alias and context, independent host tests. Never leak answer fixtures to the model or declare an unverified change complete.

## Other MoE and recurrent model candidates — not supported by this release

| Candidate | Why investigate | Required engine work |
|---|---|---|
| [OLMoE 1B–7B Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF) | 7B total / 1B active; Q4 4.21 GB | full-projection Q/K RMSNorm, unnormalized expert routing, RoPE/tokenizer parity |
| [LiquidAI LFM2.5 8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF) | 8B-class total / ~1B active; Q4 5.16 GB | gated short-convolution state plus attention and MoE; rollback, batching; custom license |
| [Granite 4.0 H Tiny](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF) | 7B total / 1B active; Q4 4.23 GB | Mamba2 hybrid state and shared-expert scaling |
| [LiquidAI LFM2.5 1.2B](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF) | Q4 0.73 GB; instruction specialist | native gated convolution/attention state and tokenizer; custom license |
| [Granite 4.1 3B](https://huggingface.co/ibm-granite/granite-4.1-3b-GGUF) | dense, Q4 2.10 GB | distinct Granite architecture qualification, not a MoE alias |
| [Ouro adaptive exit](https://huggingface.co/ByteDance/Ouro-1.4B) | trained looped transformer; fixed-depth CPU supported | community Q4 GGUF lacks learned halting tensors; gate-preserving conversion and explicit missing-depth causal KV policy remain unqualified |
| [Huginn 3.5B](https://huggingface.co/tomg-group-umd/huginn-0125) | recurrent latent reasoning | custom recurrent state and KV policy, weight conversion, trained exit behavior |

Research on [adaptive looped transformers](https://arxiv.org/abs/2609.35748) jointly optimizes the backbone and iteration decider. [Continuous depth batching](https://arxiv.org/abs/2608.09444) schedules tokens between recurrent stages and requires the correct KV history at each depth. Do not add arbitrary loops to Qwen/Llama or dynamically change the trained Nanbeige depth; this alters model semantics and can silently lower quality. Fixed-depth sharing uses one copy of weights, not one copy of every logical KV cache.

### Automatic context window

For a local model server, use `--ctx auto` instead of a fixed context.
The standalone server's historical numeric default remains 4096 for
compatibility with models that do not yet have a memory planner.
The native planner chooses the largest context that fits its conservative
memory estimate, capped by the checkpoint's trained context. It uses the
currently available physical/cgroup RAM, the configured RAM and VRAM margins,
actual GPU free memory and K/V encoding, logical attention layers (including
looped layers), and recurrent-state and prefill/decode reserves. On single CUDA
devices any explicitly selected host KV layers are budgeted separately with
their pinned-memory rounding and prefill staging; RAM and VRAM are not
interchangeable. It retains a model working-set allowance and MoE expert
streaming headroom, rather than spanning the checkpoint by swapping.

This is a conservative estimate, not a guarantee against changing system
memory demand. The loader still checks the allocation and reports its final
numeric context in `/props.context_window` and `/v1/status`. The planner
does not silently change KV quantization or use speculative drafts. Unknown
memory, own-forward/matrix-offload models, multi-device or multi-sequence
runners, draft/PLE/indexer/HC features, dynamic prefill arenas or incompatible
explicit placement (including MoE on shared/unknown device heaps) require
a numeric `--ctx N` instead. CUDA auto context uses a minimum 128 MiB VRAM
floor and the requested RAM margin (at least 512 MiB). Automatic placement
does not override the selected host/device K/V layers. Numeric settings and
fixed-shape benchmarks remain unchanged; `auto` is currently serve-only.
For automatic contexts, optional parked-conversation RAM caching defaults to
off unless explicitly requested and budgeted.

The maximum is for the selected qualified K/V placement, not a theoretical
maximum across all possible placements or quantizations. For CUDA, explicitly
set `STRATA_KV_HOST` to choose host layers if RAM allows; the planner does not
silently move K/V layers. If the selected GPU has no safe fit, startup remains
unready rather than silently switching to CPU. Choose CPU mode or a smaller
explicit context if appropriate.

Real server qualification on the pinned Ouro 1.4B Q4_K_M (CPU only):
`--ctx auto --max-ram 4096 --cpu-kv f16` resolved to 2048 tokens, while
explicit F32 resolved to 1024. Both were reported consistently by
`/props`, `/v1/status` and `/v1/models` (trained limit 65536).
An explicit 256-token context stayed 256, insufficient RAM and parallel
sequence settings stayed unready, and fixed-shape reference execution
rejected `auto`. No GPU hardware qualification or throughput claim.
