# KITT Inference

KITT Inference is an in-progress fork of RustingStrata, a Rust GGUF inference engine. Uses RustingStrata by Vasyl Trefilov. See [UPSTREAM.md](UPSTREAM.md), [NOTICE.md](NOTICE.md), and [LICENSE.md](LICENSE.md) for provenance, third-party notices, and licensing restrictions. The original author does not endorse this fork.

**Status:** the inference listener is loopback-only. An authenticated HTTPS bridge and optional Avahi discovery are available for LAN use; `kitt-session/1` is not implemented. Do not expose the HTTP port remotely. The listener rejects browser UI, administrative, file, MCP, and slot routes. Requests do not switch models; only a model selected at startup can be used. Comparative fork performance has not been measured.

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

For LAN use, `tools/kitt_tls_proxy.py` provides a bounded HTTPS bridge to a loopback listener. Both the bridge and the listener require the same `KITT_INFERENCE_API_KEY` of at least 32 printable ASCII characters. Supply the bridge with a certificate and private key for the specific private IPv4 address; clients must trust that certificate and send the API key. The bridge accepts one request per connection and is not a discovery or session service. The machine-specific desktop launcher creates a self-signed certificate and a random private API key on first use and prints their paths; transfer the certificate and API key to clients through a trusted channel. Keep the certificate's private key on the server. LAN connectivity has not been tested from another machine.

When Avahi and the Python D-Bus and GLib bindings are available, the desktop launcher also runs `tools/kitt_mdns.py`. It advertises `_kitt-inference._tcp` on the selected interface after the authenticated HTTPS endpoint reports a loaded model, and withdraws the service on shutdown. Announcements contain only the protocol version, server UUID and TLS flag. Treat discovery as untrusted and verify the certificate before sending credentials; direct HTTPS works without Avahi.

To check LAN access from a client without a GPU, copy the launcher's certificate and API key to the client through a trusted channel, keep the key file private, and replace the address and paths below. The address must match the certificate's IP or DNS name; use a new connection when selecting a different server. This example uses Python's standard library and validates the certificate and hostname:

```sh
export KITT_SERVER=192.168.1.10 KITT_PORT=8443
export KITT_CERT="$HOME/kitt-cert.pem" KITT_KEY_FILE="$HOME/kitt-api-key"
python3 - <<'PY'
import http.client, json, os, ssl

context = ssl.create_default_context(cafile=os.environ['KITT_CERT'])
with open(os.environ['KITT_KEY_FILE'], encoding='ascii') as f:
    key = f.read().strip()
conn = http.client.HTTPSConnection(os.environ['KITT_SERVER'], int(os.environ['KITT_PORT']), context=context, timeout=120)
body = json.dumps({'messages': [{'role': 'user', 'content': 'Reply with OK only.'}], 'max_tokens': 32})
conn.request('POST', '/v1/chat/completions', body, {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
response = conn.getresponse()
print(response.status, response.read().decode('utf-8'))
conn.close()
PY
```

State, cache, and data use separate KITT Inference directories. Existing RustingStrata files and weights are not migrated or deleted automatically. See [migration notes](docs/kitt-migration-baseline.md) and [calibration](docs/CALIBRATION.md) before reusing a previous installation. Inherited installers and the upstream updater are disabled; there is no KITT release installer yet.

## Development

```sh
cargo test --locked --test serve
cargo test --locked
```

Tests requiring GPU hardware or a model can skip when their prerequisites are unavailable; a skipped test does not establish backend support. See the continuation requirements in [PROMPT_CONTINUACAO.md](PROMPT_CONTINUACAO.md) for outstanding work and the [upstream documentation index](docs/README.md) for historical reference.

Debug and test profiles disable debug symbols and incremental compilation to limit build artifacts. Tests use Cargo's unoptimized default for faster compilation; set `CARGO_PROFILE_TEST_OPT_LEVEL=3` for performance-sensitive tests. Set `CARGO_PROFILE_DEV_DEBUG=1` or `CARGO_PROFILE_TEST_DEBUG=1` when source-level debugging is needed. Existing build artifacts are not removed automatically.
