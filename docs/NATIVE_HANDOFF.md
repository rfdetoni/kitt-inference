# Experimental native prefill/decode handoff (kitt-state/1)

This protocol transfers the native `KITTPC02` state between **compatible** KITT
Inference processes. It is not the NeuralSplice XKV1 format or OECP Level 2.
Use two explicitly selected machines (or separately configured local instances)
with the same checkpoint bytes, tokenizer, device/backend and physical cache
layout. The listener stays loopback-only. There is no automatic model switch,
remote file access or transfer of a non-admin chat session.

See [protocol fields and bounds](STATE_HANDOFF.md) for the wire contract.

## Enable and qualify

- Start both instances with `--state-handoff`, one slot, a strong operator-owned
  `KITT_INFERENCE_API_KEY`, sufficient `--cache-ram` and the same model alias.
  Do not combine with disk prompt caching, an RPC worker or a draft head.
- For a remote node use the existing authenticated HTTPS bridge and trust its
  certificate at the client. The bridge rejects state operations over plaintext
  HTTP and over keyless TLS, even if ordinary chat uses trusted-LAN HTTP.
- Use a dedicated test model/instance, not production chat or an occupied GPU.
  The native state includes raw token IDs and internal tensors. Neither the
  API key nor the state blob should be logged or stored by the relay.
- Read the loaded capability from `/props` (`kitt_state_handoff`) or the model
  entry in the partial OECP discovery. A null/absent capability is unsupported.
  Compare full checkpoint/layout fingerprints as well as model identity. The
  HTTP transport negotiates a bounded binary frame when both peers support it,
  and otherwise uses the legacy JSON/base64 format. The cap is constrained by
  configured body size and measured host-memory headroom. A transfer that does
  not fit is refused, not truncated or recomputed via another provider.

The Agent CLI's explicit `kitt inference placement` command compares measured
source compute, target replay, serialized network transfer and fixed overhead;
only the opted-in `--execute` path transfers. Register/trust both endpoints in
KITT's existing local inference registry first. The default is planning, not a
transfer. Supply conservative measured rates for the physical setup; an unknown
rate is not a reason to route to an unapproved server.

## Raw-token parity

For the same model and physical configuration, use raw prompt IDs (prefix plus
anchor) and a greedy output budget. The `reference` CLI returns raw IDs including
EOS from a newly reset serial runner and rejects incompatible configuration.

```sh
kitt-inference reference --model MODEL.gguf --input prompt.json --ctx 4096 > baseline.json
# Use a separately configured, opt-in handoff pair and the same raw prompt.
# Save only the candidate token_ids result to candidate.json.
kitt-inference reference --model MODEL.gguf --input prompt.json --ctx 4096 --expect candidate.json
```

`prompt.json` has the shape `{"prompt":[1,2,3],"max_tokens":32}`. Use appropriate
real token IDs from the shared tokenizer, not these illustrative IDs. Add the
same native `--gpu`/backend/KV flags to both reference runs if those are the
intended machines. Do not assume a CPU run proves GPU parity. Compare the
candidate's actual `cached_tokens` with the exact prefix length and check the
raw tokens, not only decoded text. Collect TTFT, wall time, state bytes, actual
transfer time and failures across repeated matched runs. A timeout, unsupported
layout, cache miss or reference mismatch cannot certify a route.

## Boundaries

Weights cannot be inferred identical from the model name, a matching tokenizer
or a compatible tensor shape. Different engines, GPU numerical conventions,
quantized KV layouts and recurrent/hybrid state require a lossless canonical
translator+qualification before accepting an OECP L2 route. This implementation
uses the exact native format and refuses incompatible representations. For
external engines, the Agent's optional NeuralSplice gateway can route supported
engines separately; KITT does not claim it can import their XKV snapshots.
