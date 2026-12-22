# Native KITT state handoff (experimental)

A trusted operator may explicitly start two compatible GPU inference servers with
`--state-handoff` and a strong admin API key (at least 32 printable non-space
ASCII characters, set via `KITT_INFERENCE_API_KEY`). The native listener is
loopback-only; for LAN use an authenticated HTTPS bridge that explicitly permits
these routes. Do not use a plaintext LAN or generic unauthenticated forwarding
proxy for model state. Transfer blobs contain prompt-dependent private data.

The service exposes `kitt_state_handoff` in `/props` and the model descriptor
of `/.well-known/oecp` only if a compatible single-slot GPU model is resident
and a bounded snapshot fits available memory. Compare its exact
`layout_fingerprint`, `model_fingerprint`, and state budget before transferring.
No OECP level is newly advertised: this is the separate versioned
`kitt-state/1` protocol, same native checkpoint and compatible backend/layout,
not cross-engine state translation. CPU/unsupported acceleration, draft heads,
RPC and LoRA configurations are excluded by the model. Disk-backed prompt cache
and slot files are excluded. No caller can select a filesystem path, owner or
session. Admin-only non-session state (owner 0) is the only eligible source.

All routes are POST JSON with Bearer admin authorization. Every request supplies
`model` and `model_fingerprint`. Fields here are in addition:

| Route | Required fields | Response |
| --- | --- | --- |
| `/v1/kitt/state/descriptor` | `slot: 0` | layout_fingerprint, prefix_sha256, tokens, state_bytes |
| `/v1/kitt/state/prefill` | slot: 0, layout_fingerprint, tokens: [u32...], anchor: u32 | descriptor + reused_tokens |
| `/v1/kitt/state/export` | slot: 0, layout_fingerprint, prefix_sha256 | descriptor + state (base64) |
| `/v1/kitt/state/import` | layout_fingerprint, prefix_sha256, state | imported_tokens + identity |
| `/v1/kitt/state/decode` | slot: 0, layout_fingerprint, prefix_sha256, tokens: [u32...], anchor: u32, max_tokens: 1..256 | token_ids, text (nullable), cached_tokens, prompt_tokens, finish_reason |

The explicit prefill saves the provided prefix and evaluates one extra anchor
token, which is **not** in exported state. Decode hashes the exact supplied
prefix, requires it to be fully cached before any forward, and verifies the
observed reused count; it never silently switches to cold decode. It evaluates
the anchor then greedy target logits (lowest ID on ties, includes EOS ID in the
raw result), up to the requested output bound. No grammar, tool calls, chat
template, temperature or sampling penalties are accepted on this raw-token API.

A normal non-session chat request under the same admin credential can also
reuse matching imported history through the ordinary cache; ordinary chat is
not changed, and cache reuse must be verified from its returned usage. Requests
under customer keys and server-managed session owners cannot access imported
admin state. The regular raw completions route does not retain a prefix.
A destination must not replace an equal or better local cached prefix.

Unknown fields, wrong model/layout/prefix, missing/foreign state, unsupported
backend or body and RAM limits fail closed. Transport cap is at most 32 MiB
and constrained by `--max-body` including base64 overhead; real cache budget may
be lower. Raw prefill is limited to 8192 prefix tokens and actual context.
This experimental protocol requires hardware-specific parity and latency
measurement; no speed or cross-backend exactness is established by unit tests.

`/v1/status` reports measured prefill/decode rates from the most recent successful
request of the current resident model, with monotonic sample age. Unknown or
zero-work rates remain null and unloading clears the sample.
