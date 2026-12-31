# HorizonKV long-context qualification (2026-12-31 UTC)

Candidate runtime is unchanged from branch feat/horizon-kv commit
76d474becf2fd3129e861d9f65573829aa961987.
CPU-only cloud VM, AMD EPYC 9V74, 9 reported logical CPUs, 9.7 GiB RAM.
Rust 1.101.0, locked/offline, native CPU, release opt-level 3, no LTO,
16 codegen units, no debug info; no physical GPU/Android measurement.

## Synthetic MLA attention (not full-model inference)

One layer, actual Youtu geometry (rank512, RoPE64, 16 heads), finite
deterministic inputs, F16 reference versus encrypted HKV, 512 hot tokens,
one-page prefetch; max delta zero for all 8192 output values at each
checkpoint. Truncate to 16001 and rewrite 512 rows; exact output parity.
All rows participate in both attention computations. No learned weights.

| Context | F16 attention (s) | HKV attention (s) | Max absolute difference |
|---:|---:|---:|---:|
| 32,768 | 0.018 | 0.059 | 0 |
| 65,536 | 0.050 | 0.121 | 0 |
| 131,072 | 0.097 | 0.198 | 0 |

One-layer planned RAM 950,016 bytes, disk 150,470,400 bytes at 128K
(theoretical cache budget, excludes OS file cache/other model state).
HKV exact is slower than RAM F16 in this test. This is a structural
attention and rewind gate, not 128K quality, RULER, TTFT, or real-model
throughput.

## Real cold HTTP Qwen3 0.6B

Identical pinned GGUF SHA256 b0638f08417a2d3c8652760462eb5407c6e30173cf9608ad0820757a281eea0e.
Fast CPU, 6 threads, greedy, non-thinking, 787 actual prompt tokens, zero
cached. Three codes at approximately 10%, 50%, 90% of the synthetic registry
records; correct [11253,59693,76031]. None of the three models recovered any
code, including F16, so the retrieval task cannot establish compression
accuracy. Outputs diverged; WHT3 emitted repeated zeros. No default promotion.

| KV | TTFT (s) | Prefill tok/s | Decode tok/s | Peak RSS (KiB) | Exact recall |
|---|---:|---:|---:|---:|---:|
| F16 | 69.774 | 11.310 | 4.732 | 559280 | 0/3 |
| WHT4 | 92.191 | 8.544 | 3.492 | 512404 | 0/3 |
| WHT3 | 86.807 | 9.078 | 3.755 | 512184 | 0/3 |

Single trials, shared CPU, not a speed guarantee. WHT4/WHT3 peak RSS
approximately 8.4% lower, slower prefill and different outputs. No
GPU or full long-context retrieval claim.

## Progressive full-model logits

Test functions `qwen_progressive_long_logits` and
`youtu_progressive_long_exact` use identical tokenized natural text and
prefill chunk boundaries in each arm. Qwen compares full logit distribution
with F16, top-1 and KL threshold 0.01; Youtu requires full exact equality.
The gate is deliberately strict and tests distribution changes, not
instruction-following accuracy. Qwen completed all three arms at 256, 512 and 1024 tokens with 4 Rayon
threads. Both WHT modes failed the strict quality gate. The 2048-token
extension was deliberately interrupted (not a timeout) after the decisive
1024-token result to prioritize the exact MLA path. Raw measured payload
(not process RSS):

| Tokens | Format | KV bytes | Top-1 match F16 | KL(F16‖candidate) | Incremental prefill seconds |
|---:|---|---:|---:|---:|---:|
| 256 | F16 | 29,360,128 | yes | 0 | 8.707 |
| 256 | WHT4 | 23,969,792 | yes | 0.00440622 | 8.958 |
| 256 | WHT3 | 23,511,040 | yes | 0.01872005 | 8.619 |
| 512 | F16 | 58,720,256 | yes | 0 | 21.972 |
| 512 | WHT4 | 31,768,576 | yes | 0.02751839 | 29.084 |
| 512 | WHT3 | 29,474,816 | yes | 0.00914329 | 27.316 |
| 1024 | F16 | 117,440,512 | yes | 0 | 85.500 |
| 1024 | WHT4 | 47,366,144 | yes | 0.02699780 | 121.955 |
| 1024 | WHT3 | 41,402,368 | **no** | **3.56015137** | 111.091 |

At 1K, WHT4 reduces measured KV payload 59.7%, WHT3 64.7%, but both
lose quality and are slower in this run. Keep opt-in; do not promote.
Youtu exact archive passed 256, 512, 1024 and 2048 actual model tokens,
including exact logits after rewinding to 128 and appending 3 tokens.
Pinned SHA256 0dc5a0a2111d0698d553c51b78df501d74081ea8cf623523627253fb84490301,
four Rayon threads. All finite logits exactly equal, not just argmax.
Archive hot capacity 128 tokens/layer. Elapsed 218.07 seconds; exit 0.

| Total context | Added tokens | RAM F16 prefill (s) | Archive F16 prefill (s) | Exact logits |
|---:|---:|---:|---:|---|
| 256 | 256 | 5.300 | 6.210 | yes |
| 512 | 256 | 6.621 | 10.127 | yes |
| 1024 | 512 | 15.539 | 30.277 | yes |
| 2048 | 1024 | 42.353 | 100.939 | yes |

The exact tier has a growing disk/attention overhead; at the last interval
it was 2.38x slower than RAM F16 (single trial). A separate 4096-token cold prefill completed with exact logits, RAM F16
200.441 s vs HKV 539.202 s (2.69x slower). The first 4K/8K run was
interrupted by executor suspension before a scored result; the recorded
4K result comes from a fresh retry. The incremental 8192-token checkpoint also passed: RAM F16 458.465 s
vs HKV 1436.394 s (3.13x slower). Complete 4K/8K retry finished in
2635.21 s, exit 0, with exact full logits at both checkpoints and after
rewinding to 128 and appending 3 tokens. Actual model validation reaches
8K only; the 128K result is the one-layer structural attention test.
The exact tier is a capacity feature, not a speedup. Retain it as an
explicit opt-in or memory-pressure fallback after further qualification;
do not enable WHT3/WHT4 by default.


## Reproduce on target hardware

Use the pinned GGUF files above, an existing private writable archive
directory, and the same release profile and thread count for A/B.
The model-dependent tests are explicitly ignored unless requested.

```sh
cargo test --release --locked --test horizon_kv_real synthetic_hkv_128k_attention_and_rewind -- --nocapture
KITT_CPU_RPC_TEST_MODEL=/models/Qwen3-0.6B-Q4_K_M.gguf \
KITT_LONG_LENGTHS=256,512,1024 RAYON_NUM_THREADS=4 \
cargo test --release --locked --test horizon_kv_real qwen_progressive_long_logits -- --ignored --nocapture
KITT_YOUTU_Q4_GGUF=/models/Youtu-LLM-2B.Q4_K_M.gguf \
KITT_HKV_TEST_DIR=/private/hkv KITT_LONG_LENGTHS=4096,8192 RAYON_NUM_THREADS=4 \
cargo test --release --locked --test horizon_kv_real youtu_progressive_long_exact -- --ignored --nocapture
```
