# Experimental offline XKV1 interoperation

KITT implements the dense full-prefix **f16, bf16 and f32 wire** subset of the
[NeuralSplice XKV1 specification](https://github.com/joshuaswarren/neuralsplice/blob/main/xkv-bridge/SPEC.md).
The wire codec preserves each declared encoding and head-dimension order
exactly, without requantizing or casting. The local runtime still imports
and exports **f16 only**. Its K is already rotated by ordinary split-half RoPE
and has no additional Hadamard rotation. Wire order is `[KV head, token, head dim]`.
The engine adapter currently admits only explicitly validated dense Qwen3
checkpoints, no recurrent/sparse/windowed attention, adapters, draft models,
RoPE scaling, mixed formats, or quantized KV. A lossless byte transpose alone
is not evidence of cross-engine numerical parity.

The offline entry point is separate from the authenticated `kitt-state/1`
HTTP transport. It does not auto-route chat, implement a full OECP level or
stream layers while prefill is ongoing. Only manually selected, trusted
peers/files should be used. CRC32 protects against accidental frame damage;
it does not authenticate the sender or encrypt the KV data. Treat XKV files
like private prompts. New output files are created without overwriting existing
files (0600 on Unix; protect the directory with appropriate Windows ACLs).

## Actual local entry point

Create `prompt.json` containing IDs from the exact model tokenizer, e.g.
`{"prompt":[1,2,3],"max_tokens":6}` (the IDs are illustrative). Use the same
prompt file on both sides; `max_tokens` means the total greedy output including
XKV's `next_token` and any EOS. Export uses the logits after the full prompt to
select that next token; it does not place the next token inside the KV state.

```sh
kitt-inference xkv export --model model.gguf --input prompt.json --output prefix.xkv --ctx 4096
kitt-inference xkv inspect --state prefix.xkv
kitt-inference xkv decode --model model.gguf --input prompt.json --state prefix.xkv --ctx 4096 --verify
```

The CPU path uses explicit f16 K and V even if the normal scalar CPU reference
uses f32. `--gpu --backend cuda` requests an eligible native GPU; unavailable or
unsupported configurations fail, not silently fall back. `--verify` independently
regenerates greedily using the same local model, backend and f16 cache. It exits
nonzero on token/finish mismatch. It deliberately costs a full replay; reserve
it for qualification rather than the performance path. Without `--verify`,
`reference_parity_verified` is false. Reported `reused_tokens` is zero if the
transferred first token already completes the requested output (no state
continuation occurs).

Default maximum logical state is 32 MiB; `--max-state-mib` may be 1–512.
Export and decode are further limited by available host RAM. Inspection
checks the entire stream with a 64 KiB tensor-read buffer and does not retain
KV or return raw IDs. It can inspect supported f32/bf16 files even though this
runtime refuses to import them.

After prefill, export converts and writes one layer at a time. Decode checks
the descriptor before allocating state, then reads frames directly into
private layers and converts complete layers into the eventual runtime state.
There are at most four unfinished wire layers at a time; send layers
sequentially when possible. Interleaving more than four incomplete layers
fails closed. An input is not adopted unless frame order, CRC, exact coverage,
END, EOF and the independently supplied token IDs all pass. Physical runtime
state must still fit in memory; this is not a memory-mapped GPU cache.

## Identity and external adapters

A model alias alone is not enough. KITT exports `extra.kitt_identity` with
`model_sha256`, `rope_dim`, `vocab_fingerprint` and `vocab_size`, and defaults
`model_id` to `sha256:<model_sha256>`. An explicit `--model-id` must match on
both sides. A sender must independently establish the exact checkpoint, RoPE,
KV layout and vocabulary, not copy identity fields onto unrelated state.
The digest uses SHA-256 over `kitt-checkpoint/1` (ASCII, no trailing NUL), the
number of mapped GGUF files as little-endian u64, then for every mapped file
in order its little-endian u64 byte length and complete contents, followed by
ASCII `no-aux` for this baseline. Tokenizer fingerprint is the version-1
[OECP discovery probe](OECP.md); checkpoint bytes also bind tokenizer tables.
KITT requires explicit `TOKENS` and a valid `next_token` for actual import.
Upstream frames without the identity extension can be inspected, not loaded.
A separate operator-supplied alias does not bypass identity checks.

## Validation

```sh
cargo test --locked --test xkv_cli
# Explicit cross-implementation wire qualification with NumPy installed:
KITT_XKV_UPSTREAM=/path/to/neuralsplice/xkv-bridge \
  cargo test --locked --test xkv_cli upstream_reader_writer_reframes_real_cpu_state_and_kitt_decodes -- --ignored
```

The qualification exports an actual tiny model's KITT CPU state, reads and
reframes it through the upstream Python reader/writer, and then verifies
KITT CPU continuation against independent cold generation. It is a concrete
wire interop test, **not** proof that an unrelated MLX/llama.cpp/vLLM engine
can produce identical logits or state. For physical CUDA/Vulkan/HIP and an
actual external engine, validate exact token IDs with the target checkpoint
before deployment. Q4/Q8, extra Hadamard rotation, recurrent/hybrid state,
runtime BF16/F32 import, external-engine execution parity and actual overlap
with prefill remain unsupported or unverified.

For the native GPU adapter's focused qualification, run explicitly on a
supported physical CUDA/HIP machine in F16 mode (missing hardware fails this
test rather than silently passing):

```sh
cargo test --locked --lib xkv_gpu_import_matches_independent_cold_greedy -- --ignored
```

For the separate native network placement path, the [hardware gate](HANDOFF_HARDWARE_GATE.md)
compares actual token IDs and observed cache reuse across selected authenticated
peers; never treat a simulated or loopback result as a physical LAN measurement.


For explicitly pipelined exports and their bounds, see
[optional XKV pipeline and live calibration](ASYNC_RUNTIME.md).
