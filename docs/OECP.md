# NeuralSplice / OECP-1 interoperability

This is read-only partial discovery for the upstream [OECP-1 draft](https://github.com/joshuaswarren/neuralsplice/blob/main/docs/standard/SPEC.md), not full Level 0 conformance. Ordinary OpenAI-compatible routing continues to work independently.

- `GET /.well-known/oecp` and `GET /v1/oecp/capabilities`: authenticated discovery with the same Host protection as other model endpoints. Only the currently resident model is described. Startup, loading, and unloaded states return no model entries.
- `GET /v1/oecp/stats`: admin-only aggregate telemetry (like `/metrics`), never request bodies, prompts, session IDs or file paths. Counts answered requests, uncached prompt tokens, decoded tokens and requests with nonzero cache reuse. Draft counters are scoped to the resident model and unavailable values remain null. State import/export counts refer to unsupported OECP transfers only.
- The model descriptor includes the OECP tokenizer probe fingerprint computed from the loaded tokenizer, its vocabulary size and EOS token IDs. The fingerprint is a compatibility hint, not sufficient proof of identical model weights, state layout, numeric settings or token parity.
- `supported_levels: []` is deliberate: reference determinism mode is not globally implemented, nor are execution, rollback, state import/export or layer cuts through this interface. Clients must not infer them from the discovery endpoint, `kitt-session/1`, or ordinary chat support. No POST or other mutable OECP routes are enabled.

The bridge follows existing LAN transport/authentication policies. Use HTTPS and API keys where needed; never expose a keyless server publicly. A future conformance level requires actual runtime capability negotiation and tests for cold reference output, exact batched decode and rollback on the selected model/backend before a level may be advertised.
