# Youtu-LLM-2B: native dense multi-head latent attention

This implementation qualifies Tencent Youtu-LLM-2B's specific 1.96B parameter architecture, not all DeepSeek2 GGUFs. The official [model configuration](https://huggingface.co/tencent/Youtu-LLM-2B/blob/main/config.json) has 32 layers, 16 query heads, rank-1536 Q projection, rank-512 KV latent, 64 RoPE dimensions, 128 non-rotary Q/K and 128 value dimensions. Its trained context is 131,072 tokens. The model has a custom [Tencent license](https://huggingface.co/tencent/Youtu-LLM-2B/blob/GGUF/LICENSE.txt); review it before redistribution. KITT does not distribute the model weights.

## Storage and execution

The native Rust graph follows the [llama.cpp DeepSeek2 MLA graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/deepseek2.cpp), using the converted GGUF's split K/V projections. Each causal cache row stores one normalized rank-512 latent and one rotated rank-64 key; the query's content projection absorbs the K up-projection, and the V up-projection runs after the weighted latent sum. This is mathematically equivalent to the expanded attention for these learned weights before rounding. The attention scale remains based on the original 192-dimensional key. Ordinary GQA/MHA models cannot be changed into MLA without different trained weights.

| Host cache precision | Payload per token, all 32 layers | 32,768 tokens | 131,072 tokens |
|---|---:|---:|---:|
| F32 | 73,728 B | 2.25 GiB | 9 GiB |
| F16 | 36,864 B | 1.125 GiB | 4.5 GiB |
| Q8 (32 values per F32 scale) | 20,736 B | 648 MiB | 2.53125 GiB |

For comparison, expanded per-head F16 K/V would consume 320 KiB per token (10 GiB at 32K). The F16 latent payload is 88.75% smaller. These are cache payload calculations, not measured peak process memory or a guaranteed context on a 6 GiB GPU. Model weights, working buffers and margins are additional. The auto context planner accounts for the full dense mmap working set and host cache, and does not promise the training maximum.

CPU supports runtime AVX2 attention dispatch and the optional integer weight matvec path. The fast CPU-only prefill groups up to 16 tokens layer by layer, without a full attention matrix; every latent row is appended just before its token attends. Set `KITT_MLA_TOKENWISE=1` to compare the serial fast path. Scalar reference and CUDA hybrid prefill remain serial. Compressed caches may round activations and require numerical/quality tests. Experimental single-device CUDA uses resident matrix offload and the existing MLA SIMT kernel for fitting F16 cache layers; the host copy remains authoritative. A device error propagates instead of silently evaluating on CPU. GPU memory shortage selects fewer cache layers at allocation time; the RAM context is retained. GPU weights/cache are separate from host memory reservations. No physical Turing performance or GPU parity is claimed.

## Run

Pinned files are in [model-panel.tsv](../tools/model-panel.tsv). Use Q4_K_M (1.23 GB) for the smaller weight budget, official Q8_0 (2.09 GB), or official F16 (3.93 GB) for high-precision reference.

```sh
kitt-inference check --model Youtu-LLM-2B.Q4_K_M.gguf
kitt-inference serve --model Youtu-LLM-2B.Q4_K_M.gguf --alias youtu-2b-q4 \
  --ctx auto --cpu-kv f16 --fast-cpu --think false --mtp 0 --spec-type none
# Experimental hybrid, physically unqualified:
KITT_INFERENCE_EXPERIMENTAL_MLA_CUDA=1 kitt-inference serve \
  --model Youtu-LLM-2B.Q4_K_M.gguf --alias youtu-2b-q4 \
  --ctx auto --cpu-kv f16 --fast-cpu --gpu --backend cuda --vram-margin 512 \
  --think false --mtp 0 --spec-type none
```

CPU F32 is the reference precision. Set `--cpu-kv q8` explicitly to compare a more compact host cache. The experimental GPU path accepts F32/Q8 host caches with weight offload, but GPU attention requires F16. Single sequence, text-only; no speculative decoding, RPC, LoRA or state handoff. The embedded template and tokenizer are used rather than treating another DeepSeek2 model as Youtu.

## Qualification and benchmarking

Run opt-in tests with complete, SHA-verified files:

```sh
KITT_YOUTU_Q4_GGUF=/path/Youtu-LLM-2B.Q4_K_M.gguf \
KITT_YOUTU_Q8_GGUF=/path/Youtu-LLM-2B-Q8_0.gguf \
KITT_YOUTU_F16_GGUF=/path/Youtu-LLM-2B-F16.gguf \
cargo test --release --locked --test mla_real -- --ignored --nocapture
```

Benchmark identical weights, context, prompt sizes, sampler and CPU optimization with each cache precision; stop any serving process before this comparison. For example:

```sh
kitt-inference bench --model Youtu-LLM-2B.Q4_K_M.gguf --fast-cpu \
  --cpu-kv f16 --ctx 2048 --pp 128,1024 --tg 64 --reps 3 --json-out mla-f16.json
```

Use `--cpu-kv q8` or `--cpu-kv f32` to compare the host paths. With a running server, `python3 tools/mla_task_gate.py --model youtu-2b-q4` measures three synthetic, host-verified API tasks (JSON, a simple AST-checked function and a declared tool round trip). It deliberately does not execute generated code or claim full Agent quality. Use the KITT Agent CLI's real coding benchmark for tasks completed/minute on the target hardware.


### Reference evidence

The two official GGUFs and the community quantized file were fully downloaded and SHA-256 checked. With F32 host KV, the native graph agreed with llama.cpp b13368 (7b923e60a, CPU, no repack, F32 KV, no flash attention) on all nine teacher-forced greedy IDs of the official F16 file; maximum observed log-probability discrepancy among shared top-five IDs was 0.000506.

Quantized weights are not numerically interchangeable with llama.cpp's activation quantization. On the initial F32-activation implementation, Q4_K_M matched 6/9 llama top-one IDs and Q8_0 matched 7/9. To distinguish graph correctness from that rounding difference, `tools/mla_expanded_reference.py` reconstructs *all* per-head K/V in NumPy, without the native absorbed-attention implementation, using the identical pinned GGUF and F32 dequantized activations. With NumPy 2.3.5 and gguf 0.19.0, Q4 and Q8 each matched 9/9 native argmax IDs, all 45/45 top-five IDs (sets), maximum top-five log-probability discrepancy 0.000697 and 0.003794 respectively. These are short teacher-forced probes, not general coding-quality or bitwise parity guarantees. The optional fast dot path uses activation quantization (32-wide Q8_0 blocks for legacy Q5_0/Q8_0, Q8_K for K-quants). Its output can differ, as can lower-precision latent cache.

Real startup with Q4_K_M, `--ctx auto --max-ram 4096`, selected 30,779 F32 / 61,558 F16 / 109,436 Q8 tokens; all reported ready. Those are bounded context plans, not a sustained generation test at the trained context. An HTTP Q8 grammar smoke repeated the same nine-token prompt: 8/9 tokens reused, prefill 3,557 ms to 298 ms, and both nonstream and SSE completed correctly. This is a tiny observed warm-cache comparison, not a general speedup.

In the initial Q4 HTTP panel, two of three tasks passed (JSON schema and AST-checked Python function); the declared tool round trip failed host validation. The same Q4 file under llama.cpp also passed 2/3; inspection showed the model asked for both the explicitly requested alpha key and an unsolicited beta key, so the strict host fixture refused the extra call. This does not demonstrate full Agent tool reliability. The full Agent CLI coding probe was unavailable because the lab's strong OS sandbox was not functional; do not treat it as an Agent success or disable isolation to force the benchmark.

Fast host batch regression on the actual Q4 file: 18-token prefill after a cached prefix took 0.651 s versus 2.181 s tokenwise, with identical logits, continuation and restored-prefix results. This is a single observed 3.35× prefill improvement on the lab CPU, not a physical GPU benchmark. The final all-target suite passed 1,034 tests (50 ignored opt-in/hardware cases); portable x86-64 check passed with warnings denied.


A short native benchmark on lab CPU (four worker threads, Q4 weights, context 4096, PP64/TG8, one repetition, concurrent validation workload) observed:

| Cache | Prefill tok/s | Decode tok/s |
|---|---:|---:|
| F32 | 34.4 | 13.3 |
| F16 | 29.5 | 11.6 |
| Q8 | 28.8 | 12.1 |
| F16 tokenwise control | 15.5 | 12.0 |

The F16 chunked prefill was about 1.90× faster than the tokenwise control for this short workload. Do not extrapolate to long contexts, different devices or actual agent tasks; the model's output quality and GPU execution are separate gates.

After batching and per-32 activation optimization, repeating the Q4 microtask panel on the same lab still passed 2/3; total elapsed 11.44 s (10.49 passed synthetic tasks/minute), compared with 54.71 s (2.19/minute) in the initial implementation. Different concurrent lab workloads prevent treating the ratio as a controlled performance claim. Tool round trip remains a failed host gate.


The final fast activation-quantized comparative audit (nine teacher-forced positions per case) against llama.cpp found: Q4 weights with F16 latent cache 7/9, Q8 latent 5/9; Q8 weights with F16 latent 7/9, Q8 latent 8/9. These are observed numerical deviations, not exact backend parity. F32 dequantized scalar is the reproducible reference path; compressed cache and the fast path are performance/quality trade-offs. Use F16 before trying Q8 cache, and check actual coding tasks before promoting any precision.

All six opt-in real-checkpoint integration tests passed. On a separate actual Q4 state test with unchanged scalar weights, F16 cache max absolute logit difference was 0.00586 and Q8 cache 0.50870 versus F32; the top token stayed identical in that test.
