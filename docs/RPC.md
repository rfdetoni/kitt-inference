# Layers on another machine

`--rpc` runs the first layers of a model on the GPU of another machine. The machine you type on runs the rest of the
layers, the output head and sampling. Use it when one card does not hold the model, or holds too few of its experts.

## Setup

Both machines need the same complete GGUF checkpoint, including all shards.
RPC v3 verifies the digest of every checkpoint byte and compares protocol, package version, and the
embedded source revision when installed from a pin. Unpinned builds report only their package version;
cluster provisioning should require the exact pinned revision. Older RPC versions are rejected.
The worker loads only assigned layers into the backend, but still needs the full checkpoint on disk;
a layer-only transfer requires a separate verified partial loader. Do not create sparse stand-ins.

On the worker machine:

```bash
kitt-inference rpc-worker --model model.gguf --addr 127.0.0.1:50052
```

On the main machine:

```bash
kitt-inference serve --model model.gguf --gpu --rpc 127.0.0.1:50052
```

The load prints the split, such as `layers 0-11 on 192.168.1.5:50052, 12-35 on this machine`.

- Without `--split`, layers follow measured free VRAM on GPUs or available RAM less reserve for CPU stages. This is a capacity-based split, not a speed guarantee. `--split 40,60` sets them by hand: the workers'
  shares first, in `--rpc` order, then the local devices.
- `--rpc a:50052,b:50052` uses several workers, in that order. `--device 0,1` on the main machine works too.
- A GPU worker uses one GPU (`--device N`); the CPU mode is documented below. It serves one main machine at a time and waits for the next one after it
  leaves.
- Give both machines the same `--kv` and `--llama-numerics`. A worker with other values refuses the load.
- `--fixed-experts`, `--vram-margin`, `--backend` and `--threads` on the worker work as on a normal run.

## Network

- Both native endpoints require loopback by default. Forward the loopback ports over an authenticated encrypted
  tunnel (e.g. SSH or NodexLM's TLS RPC tunnel); use a strong private shared `STRATA_RPC_KEY` on both endpoints.
  An unset key accepts only unset keys, for trusted local tests; the key goes over native TCP as plaintext.
- Direct raw LAN use is unsafe and refused unless the operator sets `KITT_INFERENCE_RPC_INSECURE_LAN=1` and a
  key of at least 32 bytes on both machines. This does not encrypt native RPC or make it suitable for untrusted networks.
- With a fixed split, the operator can pin each worker's exact stage with `--layer-range START:END` (end exclusive).
  A request for any other range is rejected before loading; the Host must retain at least the final layer.
  This is not a partial GGUF loader or an automatic transfer mechanism.
- Each token sends one hidden state each way, about 20 KB for a 27B model. A 4k-token prompt sends about 80 MB, so
  prefill over WiFi is slow. Wired Ethernet is better.
- `STRATA_RPC_TIMEOUT` sets how many seconds the main machine waits on a worker (default 120).

## What works

Generate, chat and serve with one conversation, greedy and sampled, n-gram drafts, and a local multi-GPU split with it.
MoE models and MTP drafts should work but have not been tested over the network yet.

These are refused with `--rpc`: `--parallel` above 1, images, `--prompt-cache` and slot save/restore,
`--chunk dynamic`, EAGLE3, DFlash and `--draft-model`, LoRA adapters, models with PLE layers, and the models that do not run on the
main engine (DeepSeek, GLM, Hy4, Inkling 2, Gemma 4 and the others in MODELS.md). `--cache-ram` is set to 0.

## Why the worker does not hold experts for the main machine

A worker could also hold experts that do not fit on the main card. Then every MoE layer waits for one network round
trip per token, dozens of waits per token. Whole layers on the worker cost one round trip per token.

## CPU worker (experimental)

A desktop or Android ARM64 Guest with or without a supported GPU can run a contiguous
stage with `rpc-worker --backend cpu --kv f16 --model MODEL.gguf`. The main
machine still uses a GPU. Both ends require the exact same pinned revision and
checkpoint. Only plain dense Qwen2/Qwen3 text models are currently admitted,
with F16 K/V, `--mtp 0`, and no other speculative decoding or llama numerical
override. Capacity advertised by a CPU worker is available system RAM less the
configured RAM margin, not VRAM. The stage independently rejects assignments
whose weights, context cache and scratch exceed the measured budget.
The CPU stage uses the native reference decoder, so mixed CPU/GPU performance
and raw token parity require physical qualification. Android still requires
the signed APK/foreground service integration.

### Scoped dense stage artifacts

For a plain dense Qwen2/Qwen3 single-file GGUF, the coordinator may export an exact contiguous interval before loading the worker. The resulting artifact contains only that interval's tensor bytes, exact architecture metadata, original checkpoint identity, and the vocabulary size (not vocabulary weights). It is not a standalone model.

```sh
kitt-inference rpc-export --model model.gguf --layer-range 0:4 --output stage.gguf
kitt-inference rpc-worker --model stage.gguf --backend cpu --kv f16 --layer-range 0:4 --stage-sha256 "$AUTHENTICATED_STAGE_SHA256" --stage-origin "$AUTHENTICATED_CHECKPOINT_IDENTITY"
```

The authenticated coordinator must bind the raw stage SHA-256, range and original KITT checkpoint identity into its signed placement. Never trust the stage's self-declared origin. A worker confirms the artifact digest and exact scope before listening; generic generation cannot load the stage. The host must use the matching explicit layer split. For plain dense **Qwen3**, pass the same explicit `--backend cuda`, `hip`, or `vulkan` to **both** `rpc-export` and `rpc-worker`. This lets the Host reject unsupported source weights before transfer without opening a GPU and lets the worker upload just its own layers. Coordinators must pin a compatible engine revision (`gpu_scoped_stage_v1` placement capability); older exporters reject the backend argument. The worker requires F16 K/V, one slot and no speculation; accepted matrix types are F32/F16/Q4_0/Q4_K/Q6_K/Q8_0 and norms must be F32/F16. Unsupported placements are rejected, never silently loaded on CPU or replaced with a full GGUF. Qwen2 GPU kernels currently require unsplit CUDA; Qwen2 compact stages work on CPU only. Split-source GGUF, MoE, LoRA, recurrent/looped and speculative models are outside compact-stage support. This command does not distribute weights itself.
To qualify the scoped GPU path on a specific card and quantization, set `KITT_INFERENCE_MODEL` to the full dense Qwen3 GGUF and `KITT_INFERENCE_TEST_BACKEND` to an explicit backend, then run `cargo test --locked --test rpc_scoped_gpu -- --ignored --nocapture`. This gate runs the production exporter and worker and compares hidden rows on the **same device**; it errors if the model/device is unavailable. A passing CPU or synthetic test is not a physical GPU qualification.

Remote prefill uses a bounded FIFO between stages: each worker runs a
different prompt chunk concurrently, and the Host consumes complete chunks in
order. It retains exact F32 wire rows and one in-flight request per worker.
Microbatches are bounded by the smallest negotiated nonzero worker chunk and
the Host buffer, allowing overlap even if an entire prompt fits in that buffer.
This applies to single-slot non-recurrent text prefill with no draft heads,
image positions, shared PLE history or periodic expert adaptation; `STRATA_PF_PIPE=0` selects the sequential reference.
A failed pipeline resets all layers instead of continuing a partial prompt;
a broken transport is closed and must be re-established. Decode remains
causally sequential. The memory bound is one queued activation chunk per hop
plus the chunk each stage is computing (and reusable per-connection wire
buffers). A physical mixed GPU/CPU cluster is required to measure speedup.
