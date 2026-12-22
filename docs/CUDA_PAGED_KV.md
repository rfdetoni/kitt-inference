# Experimental hardware-paged KV on CUDA

`KITT_CUDA_PAGED_KV=1` opts in on a supported CUDA driver/device for a
plain, dense, single-device Qwen3 model with F16 K and V and no draft head,
LoRA, host KV/weight spill, recurrent/sparse layers, or sliding window.
The driver capability and minimum mapping granularity are checked. Other
models/backends keep their normal contiguous allocation. Unset or set this
variable to `0` for the existing baseline. No paging or kernel change is on
by default. While enabled the path is text-only; image requests require
disabling it. A paged allocation never enters CPU host attention.

```sh
KITT_CUDA_PAGED_KV=1 kitt-inference serve --gpu --backend cuda \
  --kv f16 --parallel 3 --ctx 4096 --model model.gguf
```

This is actual **physical GPU paging** via
[NVIDIA CUDA Virtual Memory Management](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html),
not the separate host-side parked-cache optimization. The driver maps
independent physical VRAM pages into each attention tensor's contiguous
virtual address range. Existing CUDA attention kernels read that address
normally; this is **not** a new FlashInfer or software block-table kernel.
Growth remaps existing pages without copying them, adding modest rounded
headroom; virtual mapping time and graph recapture are not free.

A single-prompt admission can reuse initialized **complete pages** that
exactly match a saved text prefix on another slot of the same model and
cache owner. The physical backing is shared inside the process. Different
owners, shifted/image caches, incomplete pages and speculative/unfinished
batch prefixes are not aliased. An overwrite or rewind copies only affected
shared pages; reset detaches aliases before clearing. Growth, COW and alias
plans prepare a replacement mapping before changing live addresses.
A parked state restored into a slot previously shared by another owner
stages its active prefix and detaches every old shared page, even beyond
the new position. Discarded aliases are replaced with blank pages rather
than copying the old owner's KV. The prior saved state can still be parked
under the normal cache budget; a failed mapping or upload leaves it in place.
A refused alias falls back to ordinary prefill. An architectural, driver capability, or initial allocation rejection
keeps the contiguous baseline before a model becomes live. Later growth
or COW allocation failures remain errors rather than silently change cache
format.

Each tensor is bounded to 4,096 physical-page references and each loaded
model to 131,072 mappings. Logical mapped bytes and unique physical bytes
can be compared through `GpuModel::paged_kv_bytes()` (not total VRAM).
The available physical memory and configured VRAM margin are checked before
allocation. Authenticated owner IDs remain the same ones used by the
existing exact prefix cache; no extra trust, transport or permissions are
introduced. Wire and disk formats are unchanged.

## Validation

```sh
cargo test --locked --lib paged_kv
KITT_CUDA_PAGED_KV=1 cargo test --locked --lib \
  cuda_paged_kv_owner_cow_and_raw_greedy_parity -- --ignored --nocapture
```

The first command checks exact aligned prefix, page-write and owner-change
planning and compares a CPU simulation byte-for-byte against a contiguous buffer. The
second runs real CUDA attention on a tiny dense GGUF with three slots,
requires a CUDA device supporting VMM, compares raw greedy IDs with a cold
slot, verifies physical page accounting and checks an aliased source is
unchanged by a different-owner short restore or rewind/write into the target. It fails if physical CUDA
VMM is unavailable. This is experimental until measured on actual GPU
hardware; no throughput or RTX 2060 speedup is claimed. On a physical
machine, compare matched `serve` workloads with opt-in off/on, and track
unique physical KV, peak VRAM, TTFT and p95 decode latency.
