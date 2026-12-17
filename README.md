# KITT Inference

KITT Inference is an in-progress fork of RustingStrata, a Rust GGUF inference engine. Uses RustingStrata by Vasyl Trefilov. See [UPSTREAM.md](UPSTREAM.md), [NOTICE.md](NOTICE.md), and [LICENSE.md](LICENSE.md) for provenance, third-party notices, and licensing restrictions. The original author does not endorse this fork.

**Status:** local inference only. TLS, LAN serving, discovery, and `kitt-session/1` are not implemented. Do not expose the HTTP port remotely. The listener rejects browser UI, administrative, file, MCP, and slot routes. Requests do not switch models; only a model selected at startup can be used. Comparative fork performance has not been measured.

## Build and run

Install a Rust toolchain supporting edition 2024, then build from this checkout:

```sh
cargo build --release --locked
./target/release/kitt-inference serve --help
./target/release/kitt-inference bench --help
```

With an existing local GGUF file, for example:

```sh
./target/release/kitt-inference serve --model /path/to/model.gguf --addr 127.0.0.1:8080
```

Add `--gpu` and a compatible installed backend when appropriate. Only load files you are authorized to use. Model and architecture notes are in [docs/MODELS.md](docs/MODELS.md); [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md) and [docs/HIP.md](docs/HIP.md) describe upstream hardware support, which has not all been validated in this fork.

The local API supports `/health`, `/props`, `/v1/status`, `/v1/models`, and inference endpoints including `/v1/chat/completions`. `/props` reports only the capabilities currently available. Configure a local key using `KITT_INFERENCE_API_KEY` rather than passing a secret in process arguments. See `serve --help` for the current flags. The inherited [usage guide](docs/USAGE.md) is still being migrated and is not remote deployment guidance.

State, cache, and data use separate KITT Inference directories. Existing RustingStrata files and weights are not migrated or deleted automatically. See [migration notes](docs/kitt-migration-baseline.md) and [calibration](docs/CALIBRATION.md) before reusing a previous installation. Inherited installers and the upstream updater are disabled; there is no KITT release installer yet.

## Development

```sh
cargo test --locked --test serve
cargo test --locked
```

Tests requiring GPU hardware or a model can skip when their prerequisites are unavailable; a skipped test does not establish backend support. See the continuation requirements in [PROMPT_CONTINUACAO.md](PROMPT_CONTINUACAO.md) for outstanding work and the [upstream documentation index](docs/README.md) for historical reference.

Debug and test profiles disable debug symbols and incremental compilation to limit build artifacts. Tests use Cargo's unoptimized default for faster compilation; set `CARGO_PROFILE_TEST_OPT_LEVEL=3` for performance-sensitive tests. Set `CARGO_PROFILE_DEV_DEBUG=1` or `CARGO_PROFILE_TEST_DEBUG=1` when source-level debugging is needed. Existing build artifacts are not removed automatically.
