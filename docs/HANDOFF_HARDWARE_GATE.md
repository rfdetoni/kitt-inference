# Native handoff: GPU and LAN qualification

Use this opt-in test on two **dedicated, explicitly authorized** KITT Inference
instances and with synthetic or disposable inputs. It runs the actual source
prefill, export, import, and target decode HTTP routes and compares the raw
output IDs (including EOS) to a separate cold, serial reference on the target
GPU. It does not turn on automatic routing or claim cross-engine or OECP
conformance. Use [the chat benchmark](NEURALSPLICE.md#measuring-a-real-gain)
separately for application workloads and TTFT.

## 1. Capture a cold GPU oracle on the target

Before starting its server, use the same binary, checkpoint, backend, device,
context and KV flags intended for the target. No standby GPU server is needed
during reference capture. Each case starts a fresh serial runner; this may
take time on a large checkpoint (adjust `--timeout-seconds` if necessary).
Prepare a private `cases.json` with 1–20 cases,
each containing `tokens` (1–8192 valid tokenizer IDs), `anchor` (the next input
ID) and `max_tokens` (1–256). Give each case a distinct first token to avoid
cross-case cache hits. Keep each prefix small enough for the configured cache,
body limits and available RAM.

```json
[
  {"tokens":[1,2,3],"anchor":4,"max_tokens":8},
  {"tokens":[5,2,3],"anchor":4,"max_tokens":8}
]
```

These IDs are illustrative; use IDs valid for the selected model. Capture:

```sh
python3 tools/handoff_hardware_gate.py reference \
  --kitt /path/to/kitt-inference --model-file /path/to/model.gguf \
  --backend cuda --device 0 --ctx 4096 --kv f16 \
  --cases cases.json --output oracle.json
```

The oracle includes raw output IDs and is created without overwriting an existing
file (permissions 0600 on POSIX). Transfer it privately if your test relay is a
different machine. Treat the cases and oracle as sensitive and delete both when
no longer needed. The timing report does not contain raw IDs, text, state,
prompt digest or keys.

## 2. Measure the selected endpoints

Start the two `--state-handoff` servers with an identical alias, compatible native
GPU layout and the needed RAM budget. Confirm each
server's ID from its local `GET /props` on that host rather
than accepting the first ID seen from the LAN. For remote peers use the
authenticated HTTPS bridge, with certificates checked against the specified CA
and bearing the literal IP in their subject alternative names. Load each
peer's own admin key into `KITT_HANDOFF_SOURCE_KEY` and
`KITT_HANDOFF_TARGET_KEY` (do not put them on the command line). No requests
follow redirects or use ambient proxies. Both keys, pins and any CA files are
scoped to the named peers.

```sh
python3 tools/handoff_hardware_gate.py run --execute \
  --source https://192.168.1.10:8443 --source-id SOURCE_SERVER_ID --source-ca source-ca.pem \
  --target https://192.168.1.11:8443 --target-id TARGET_SERVER_ID --target-ca target-ca.pem \
  --model same-model-alias --cases cases.json --oracle oracle.json \
  --output handoff-report.json
```

Use fresh instances before rerunning the same cases; the tool never erases
foreign or existing state. Use `--max-state-mib` up to 32 only if both peers can
support it. `--transport auto` uses binary when both peers advertise it,
otherwise legacy JSON. Explicit `--transport binary` refuses absent support;
the gate never retries a failed transfer using a different transport. To
intentionally compare binary and JSON, restart both servers between arms and
use the same cases, topology and model flags. `--allow-loopback` is for a
local test only; its output is marked `loopback_only`, not a LAN result.

Look for both exact raw token parity and complete target prefix reuse. The
tool fails without a success report if the target already has the tested
prefix, the source reuses warm tokens, peers change identity/configuration,
cache counts or raw IDs differ, or transfer fails. The wall times include
HTTP/TLS, queueing, serialization, and model work associated with each route.
In particular `export_relay_import_ms` is the complete relay stage, not
isolated link latency or network bandwidth. Raw decode is not streamed, so
TTFT is explicitly unavailable. A successful gate qualifies only the checked
pair, build, model and cases, not a speedup over a locally prefilling target.
Measure cold target replay separately before deciding when to split inference.

## 3. Optional Core ML helper check

On a Mac with [the optional helper](HOST_ADVISOR.md#lookup-policy-and-optional-core-ml-advisor)
built, check that the process returns a bounded advice byte and rejects an
invalid request:

```sh
python3 tools/handoff_hardware_gate.py ane \
  --helper /tmp/kitt-ane-advisor --model /tmp/kitt-policy.mlmodelc
```

A successful protocol check is not proof that Core ML ran a prediction (the
helper can return a pressure-only limit), much less that it ran on the Apple
Neural Engine. The output explicitly marks ANE execution unverified; confirm
the execution device with a Core ML Instruments trace on that Mac.
