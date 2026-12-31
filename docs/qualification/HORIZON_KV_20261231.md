# HorizonKV candidate qualification (2026-12-31 UTC)

Runtime commit: [a5d4b8f](https://github.com/rfdetoni/kitt-inference/commit/a5d4b8fd0a95284bb56d0b0046d37654e2da2119)
(tree `5cdaa63e27584916fd316bd936743e8c699c931d`, based on main
`b51c744ede680ba1cc05da2d218676d2be255532`). No main/production change.
Physical CUDA/HIP/Vulkan/Android unavailable; no physical GPU or speed claim.

## Local checks

- Rust 1.101.0; offline, locked. `cargo test --offline --locked --lib --test horizon_kv_real -j2`:
  571 library tests passed, 0 failed, 24 ignored; 2 real model tests compiled.
- `cargo check --offline --locked --all-targets -j2`: passed.
- Encrypted archive tamper rejection, unique nonce after rewrite, disk budget,
  320-token asynchronous cold-page scan and rewind; exact synthetic F16
  attention match after rewind; dense two-layer Qwen synthetic 257-token
  cold compression and rewrite; request owner spoof explicitly rejected.
- CLI help exposes all opt-in flags. A preexisting sandbox test requires a
  writable HOME; test harness used a disposable directory rather than
  modifying the test or skipping it.
- Only two existing transitive packages are now used directly: pinned
  `ring=0.17.14` and `zeroize=1.9.1`. No new resolved packages.

## Real Qwen3 0.6B

Official [Q4_K_M](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/8e42d41f70cb6c571f58c3f31bd9287b372d97cc/Qwen3-0.6B-Q4_K_M.gguf),
SHA-256 verified `b0638f08417a2d3c8652760462eb5407c6e30173cf9608ad0820757a281eea0e`.

Initial all-row WHT4 experiment (before correction) in reference CPU math:
first four-token prompt, first teacher-forced position, top-one mismatch,
KL(F16‖WHT4) = 0.676120. This failed the 0.01 gate. No production/default use.

Corrected implementation preserves sink and recent pages in F16.
In two four-token prompts, four teacher-forced positions each, both WHT4
and WHT3 matched F16 8/8, maximum KL printed 0.000000, same fast CPU
activation path. This tests **only the exact hot path**, not cold quantization.
Aged pages deliberately remain opt-in; no long-context quality claim.

## Real Youtu-LLM-2B

Community [Q4_K_M](https://huggingface.co/mradermacher/Youtu-LLM-2B-GGUF/blob/7ed9dd15ff15523ac42e0d5ad33e23e4a6c54318/Youtu-LLM-2B.Q4_K_M.gguf),
SHA-256 verified `0dc5a0a2111d0698d553c51b78df501d74081ea8cf623523627253fb84490301`.

Actual test passed using `KITT_HKV_TEST_TOKENS=40`, `hot_tokens=32`,
exact F16, fast CPU, two Rayon threads, debug build: complete logits equal
after 40-token prefill and after rewind into the archived prefix (position
8) followed by three new tokens. One real cold page per layer was exercised;
asynchronous multi-page prefetch is covered by the 320-token synthetic test.
Elapsed host test time 216.28 s on shared debug runner, **not** a production
inference benchmark. No prompt text, user data, or model weights committed.

## Actual cold-compression probe status

The revised bounded program computes the F16 teacher reference once, then
evaluates both WHT arms. On the same Qwen3-0.6B checkpoint with 193 prompt
tokens, one prompt/position, fast CPU and two threads, the debug process
timed out at 240 seconds before reporting a comparison (exit 124).
This is **inconclusive**, not a passing quality check or evidence of
regression from cold compression. Keep both WHT modes explicit and run
the following on a release build on the target hardware:

```sh
KITT_CPU_RPC_TEST_MODEL=/path/Qwen3-0.6B-Q4_K_M.gguf \
KITT_HKV_FAST_CPU=1 KITT_WHT_TEST_TOKENS=193 \
KITT_WHT_TEST_PROMPTS=1 KITT_WHT_TEST_STEPS=1 \
  cargo test --release --locked --test horizon_kv_real qwen_wht_quality_against_f16 -- --ignored --nocapture
```

A short 193-token probe exercises only the first aged page; long-context
RULER and coding recall remain required. The archive uses exact F16, whereas
WHT uses intentionally lossy compression. Neither is a GPU throughput claim.
