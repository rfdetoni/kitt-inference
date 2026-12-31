# Experimental HorizonKV-inspired inference

Source of inspiration: [HorizonKV v0.9.0 (Ash Hart, MIT)](https://github.com/ashhart/HKV/tree/9e08461fee4a88f48292170f832b155ad542dc96).
KITT implements its own native Rust path; no Python or Zig runtime and no imported
HorizonKV session format. The existing RustingStrata license and notices remain intact.

## Exact F16 cold tier (Youtu MLA)

```sh
mkdir -m 700 -p "$HOME/.local/state/kitt-inference/hkv"
kitt-inference serve --model Youtu-LLM-2B.Q4_K_M.gguf --ctx auto \
  --cpu-kv f16 --hkv-dir "$HOME/.local/state/kitt-inference/hkv" \
  --hkv-hot-tokens 512 --hkv-disk-mib 8192
```

- Opt-in, single-session Youtu MLA only. Native CPU latent attention and the
  existing experimental CUDA **matrix** offload (if explicitly enabled) can
  use this; the CUDA latent KV mirror is disabled for the tiered path. Dense
  Qwen GPU remains on its existing host KV / CUDA paged KV paths.
- Cold storage is lossless relative to existing F16 cache precision. 32-token
  pages; read complete pages once for all adjacent query heads. One-page
  asynchronous prefetch for eight or more cold pages, bounded channel;
  `--hkv-no-prefetch` provides a comparison arm.
- A per-layer random AES-256-GCM key, authenticated page number, monotonic
  nonce across rewind/reset, private create-new file (unlinked on Unix,
  delete-on-close on Windows). No cross-session disk reuse or portable
  persistence. Prefix reuse is scoped to the server-authenticated owner; a
  different owner gets a fresh archive/key. I/O/authentication errors propagate; no silent incomplete
  attention. Keys not persisted; OS swap, page cache and privileged access
  remain outside the guarantees. Do not point to an untrusted directory.
- `--ctx auto` checks trained context, memory budget, and aggregate archive
  quota. Disk quota is a size ceiling, **not** a guarantee of free disk;
  actual storage failure is an error. OS filesystem cache and other runtime
  allocations are not included in the KV payload estimate.
- `--hkv-epsilon 0.001` is an optional approximate attention experiment:
  block means and radii, at most four cold pages selected by cross-head
  priority; remaining blocks contribute a value moment and estimated mass.
  A conservative local L2 estimate over every head must pass, otherwise the
  exact full F16 page scan runs. It is not a formally certified
  floating-point or whole-model logit guarantee. Default is exact.
  Long-context dense prompts may force the exact scan, making NVMe slower.

## WHT3/WHT4 host KV (opt-in)

```sh
kitt-inference serve --model Qwen3-4B-Q4_K_M.gguf --ctx auto --cpu-kv wht4
```

Plain dense text Qwen2/Qwen3 CPU with head dimension divisible by 128, or
Youtu MLA. Dense Qwen retains the first 64-token sink page and two recent 64-token pages in F16; only complete older pages are compressed. Rewinding an aged cache re-prefills rather than treating an already-quantized page as hot F16. Reuses the pre-existing native TurboQuant WHT/centroid encoding.
WHT query and weighted output are rotated once per head; cold row values are
read directly in rotated space. Youtu keeps RoPE at F16 and rotates only the
latent content. Compressed caches are separate from the exact archive; do not
combine them or assume their residual error is bounded against F16.

| Cache payload | F16 | WHT4 | WHT3 |
|---|---:|---:|---:|
| Dense 128-D head (one K or V row) | 256 B | 68 B | 52 B |
| Youtu 512 latent + 64 RoPE row | 1152 B | 400 B | 336 B |

The dense payload rows in the table apply to cold pages only; the exact hot pages and transient conversion are budgeted separately. Youtu currently quantizes the entire latent, with F16 RoPE. For Youtu at 32K, the 32-layer F16 cache has 1.125 GiB logical KV;
WHT4 has 400 MiB; WHT3 has 336 MiB. These are payload calculations, not
measured process memory. For exact archive with 512 hot tokens, planned
hot payload is 18 MiB, before metadata, staging and other allocations.
Initial full-WHT dense Qwen3-0.6B failed the strict four-token quality probe (top-1 mismatch, KL 0.676120). The dense cold-only path specifically removes that short-context degradation; cold-page quality remains experimental and must be checked on long prompts. No auto selection or default change until real quality/throughput evidence.

## Qualification

```sh
cargo test --locked --lib hkv
cargo test --locked --lib horizon_kv
KITT_YOUTU_Q4_GGUF=/path/model.gguf KITT_HKV_TEST_DIR=/path/private-dir \
  cargo test --release --locked --test horizon_kv_real youtu_exact_archive_logits_and_rewind -- --ignored --nocapture
KITT_CPU_RPC_TEST_MODEL=/path/qwen3.gguf \
  cargo test --release --locked --test horizon_kv_real qwen_wht_quality_against_f16 -- --ignored --nocapture
```

Use identical checkpoints, `bench --help` parameters, and contexts for F16,
Q8, WHT4, WHT3, HKV exact, HKV prefetch off and residual. Capture peak RSS,
VRAM, actual disk bytes/IO, TTFT, decode p95 and generated token IDs. Use
RULER and real multi-file coding tasks before promotion. The real archive probe defaults to 320 tokens; set `KITT_HKV_TEST_TOKENS=40` for a short cold-page test. Set `KITT_HKV_FAST_CPU=1` to compare both Qwen arms with the same fast activation path. The dense WHT panel defaults to four tokens (exact hot-path check); set `KITT_WHT_TEST_TOKENS=193` or greater to exercise compressed cold pages. For a quick smoke, `KITT_WHT_TEST_PROMPTS=1 KITT_WHT_TEST_STEPS=1` tests one predeclared prompt and position per arm; this is not the full panel. The short quality
gate alone does not establish long-context recall. No physical hardware gain
or full HorizonKV compatibility is claimed here.

Future qualification: extend pages and sparse/residual attention to the
native dense CUDA/HIP kernels, combine exact paged GPU + host tiers, extend
to RPC stage ownership and compatible revisions, and remeasure on Turing
and Android ARM64; no new unqualified RPC protocol or GPU dispatch.
