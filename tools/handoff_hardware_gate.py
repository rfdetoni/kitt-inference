#!/usr/bin/env python3
"""Qualify an explicit KITT Inference GPU handoff pair against cold raw IDs."""
import argparse
import base64
import hashlib
import http.client
import ipaddress
import json
import os
import platform
import re
import ssl
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

CONTROL = 128 * 1024
MAX_STATE = 32 * 1024 * 1024
MAX_CASES = 20
TIMEOUT = 180
BINARY = "kitt-state-binary/1"
MEDIA = "application/vnd.kitt.state-binary"
STATE = "/v1/kitt/state/"
GPU = {"cuda", "hip", "vulkan"}
LAN = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7"))


class GateError(ValueError):
    pass


def require(check, message):
    if not check:
        raise GateError(message)


def integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def token(value):
    return integer(value, 0, 2**32 - 1)


def sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def decode_json(raw):
    try:
        def unique(pairs):
            obj = dict(pairs)
            require(len(obj) == len(pairs), "duplicate JSON fields")
            return obj
        return json.loads(raw, object_pairs_hook=unique)
    except (ValueError, UnicodeError, RecursionError):
        raise GateError("malformed JSON") from None


def object_json(raw):
    value = decode_json(raw)
    require(isinstance(value, dict), "expected a JSON object")
    return value


def json_bytes(value):
    return json.dumps(value, separators=(",", ":")).encode()


def read_file(path, limit=MAX_CASES * CONTROL):
    with path.open("rb") as file:
        raw = file.read(limit + 1)
    require(len(raw) <= limit, "input file exceeds limit")
    return decode_json(raw)


def write_new(path, value):
    # The oracle contains real raw token IDs, not hashes or decoded text.
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def read_cases(path):
    cases = read_file(path)
    require(isinstance(cases, list) and 1 <= len(cases) <= MAX_CASES, "expected 1–20 token cases")
    first_ids = set()
    for case in cases:
        require(isinstance(case, dict) and set(case) == {"tokens", "anchor", "max_tokens"}, "invalid token case fields")
        tokens = case["tokens"]
        require(isinstance(tokens, list) and 1 <= len(tokens) <= 8192 and all(map(token, tokens))
                and token(case["anchor"]) and integer(case["max_tokens"], 1, 256), "invalid token case bounds")
        require(tokens[0] not in first_ids, "use distinct first token IDs to prevent partial warm hits across cases")
        first_ids.add(tokens[0])
    return cases


def prefix_hash(tokens):
    return hashlib.sha256(b"kitt-handoff-prefix/1\0" + struct.pack("<Q", len(tokens))
                          + struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def case_id(case):
    return hashlib.sha256(json_bytes([case["tokens"], case["anchor"], case["max_tokens"]])).hexdigest()


def generation(value, case, eos):
    ids, finish = value.get("token_ids"), value.get("finish_reason")
    require(isinstance(ids, list) and 1 <= len(ids) <= case["max_tokens"] and all(map(token, ids)),
            "invalid raw generation token IDs")
    require((finish == "length" and len(ids) == case["max_tokens"] and not any(t in eos for t in ids))
            or (finish == "eos" and ids[-1] in eos and not any(t in eos for t in ids[:-1])),
            "invalid raw generation finish")
    return ids, finish


def receive_eos(value):
    require(isinstance(value, list) and 0 < len(value) <= 128 and all(map(token, value)), "invalid EOS IDs")
    return set(value)


def reference(args, cases):
    rows, identity = [], None
    for case in cases:
        command = [str(args.kitt), "reference", "--model", str(args.model_file), "--input", "-", "--handoff-layout-fingerprint",
                   "--gpu", "--backend", args.backend, "--ctx", str(args.ctx), "--kv", args.kv]
        for device in args.device or []:
            command.extend(("--device", device))
        child = subprocess.run(command, input=json_bytes({"prompt": case["tokens"] + [case["anchor"]],
                               "max_tokens": case["max_tokens"]}), stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, timeout=args.timeout_seconds)
        require(child.returncode == 0 and len(child.stdout) <= CONTROL,
                "native GPU reference failed; check the same reference command locally")
        raw = object_json(child.stdout)
        fingerprint = raw.get("handoff_layout_fingerprint")
        require(raw.get("schema") == "kitt-reference/1" and raw.get("backend") == args.backend
                and raw.get("context") == args.ctx and raw.get("drafts") is False
                and integer(raw.get("cached_tokens"), 0, 0) and raw.get("temperature") == 0
                and raw.get("prompt_tokens") == len(case["tokens"]) + 1 and sha256(fingerprint)
                and isinstance(raw.get("engine_version"), str),
                "reference is not a cold, matched native GPU runner")
        eos = receive_eos(raw.get("eos_token_ids"))
        current = {"backend": args.backend, "layout_fingerprint": fingerprint,
                   "context": args.ctx, "engine_version": raw["engine_version"], "eos_token_ids": sorted(eos)}
        require(identity is None or identity == current, "reference identity changed between cases")
        identity = current
        ids, finish = generation(raw, case, eos)
        rows.append({"case": case_id(case), "token_ids": ids, "finish_reason": finish})
    return {"schema": "kitt-handoff-oracle/1", **identity, "cases": rows}


@dataclass
class Endpoint:
    label: str
    origin: str
    pin: str
    key: str = field(repr=False)
    ca_file: Path | None = None

    def __post_init__(self):
        try:
            url = urlsplit(self.origin)
            address = ipaddress.ip_address(url.hostname or "")
            require(url.scheme in {"http", "https"} and url.port is not None and 1 <= url.port <= 65535
                    and not (url.path or url.query or url.fragment or url.username or url.password or "%" in url.netloc)
                    and bool(self.pin) and len(self.pin) <= 256, "invalid endpoint or pinned server ID")
            require(address.is_loopback or any(address in network for network in LAN), "use literal loopback or private LAN IP addresses")
            require(url.scheme == "https" or (address.is_loopback and self.ca_file is None), "private LAN state requires verified HTTPS")
        except ValueError as exc:
            if isinstance(exc, GateError):
                raise
            raise GateError("invalid endpoint or pinned server ID") from None
        require(len(self.key) >= 32 and all(33 <= ord(c) <= 126 for c in self.key), f"{self.label} needs its own admin key")
        self.url, self.loopback = url, address.is_loopback
        self.context = ssl.create_default_context(cafile=str(self.ca_file) if self.ca_file else None) if url.scheme == "https" else None

    def request(self, path, body=None, *, content_type="application/json", accept="application/json",
                limit=CONTROL, status=200):
        cls = http.client.HTTPSConnection if self.context else http.client.HTTPConnection
        opts = {"context": self.context} if self.context else {}
        conn = cls(self.url.hostname, self.url.port, timeout=TIMEOUT if path.startswith(STATE) else 15, **opts)
        try:
            headers = {"Authorization": "Bearer " + self.key, "Accept": accept, "Connection": "close"}
            if body is not None:
                headers["Content-Type"] = content_type
            conn.request("GET" if body is None else "POST", path, body, headers)
            with conn.getresponse() as reply:
                require(reply.status == status, f"{self.label} {path}: HTTP {reply.status} (expected {status})")
                require(reply.getheader("Content-Type", "").split(";", 1)[0].strip().lower() == accept
                        and reply.getheader("Content-Encoding", "identity").lower() == "identity",
                        f"{self.label} {path}: unexpected media type")
                length = reply.getheader("Content-Length")
                require(length is not None and length.isascii() and length.isdecimal() and len(length) <= 10
                        and 0 < int(length) <= limit and reply.getheader("Transfer-Encoding") is None,
                        f"{self.label} {path}: missing/invalid fixed body length")
                raw = reply.read(int(length))
                require(len(raw) == int(length), f"{self.label} {path}: truncated body")
        except (http.client.HTTPException, OSError):
            raise GateError(f"{self.label} {path}: network/TLS response unavailable") from None
        finally:
            conn.close()
        return object_json(raw) if accept == "application/json" else raw

    def json(self, path, body=None, **kwargs):
        return self.request(path, json_bytes(body) if body is not None else None, **kwargs)


def discover(peer, alias):
    props = peer.json("/props")
    cap = props.get("kitt_state_handoff")
    boot = props.get("boot_id")
    require(props.get("provider") == "kitt-inference" and props.get("api_version") == 1
            and props.get("loaded_model") == alias and props.get("server_id") == peer.pin
            and isinstance(boot, str) and 0 < len(boot) <= 256
            and isinstance(cap, dict) and cap.get("protocol") == "kitt-state/1"
            and cap.get("owner") == "admin" and integer(cap.get("slots"), 1, 1)
            and cap.get("raw_prefill") is True and cap.get("raw_decode") is True
            and sha256(cap.get("layout_fingerprint"))
            and integer(cap.get("max_prefill_tokens"), 1, 8192)
            and integer(cap.get("max_decode_tokens"), 1, 256)
            and integer(props.get("context_window"), 1, 2**32 - 1),
            f"{peer.label}: pinned resident GPU handoff unavailable")
    fp = props.get("model_fingerprint")
    require(isinstance(fp, str) and fp.startswith("sha256:") and sha256(fp[7:]), f"{peer.label}: invalid model identity")
    oecp = peer.json("/v1/oecp/capabilities")
    engine, hw, models = (oecp.get(k) for k in ("engine", "hardware", "models"))
    require(isinstance(engine, dict) and engine.get("name") == "kitt-inference" and engine.get("server_id") == peer.pin
            and engine.get("boot_id") == boot and isinstance(engine.get("version"), str)
            and isinstance(hw, dict) and hw.get("accelerator_kind") in GPU
            and isinstance(models, list) and len(models) == 1 and isinstance(models[0], dict)
            and models[0].get("model_id") == alias and models[0].get("model_fingerprint") == fp
            and models[0].get("kitt_state_handoff") == cap
            and isinstance(models[0].get("tokenizer"), dict),
            f"{peer.label}: discovery has no consistent GPU identity")
    eos = sorted(receive_eos(models[0]["tokenizer"].get("eos_token_ids")))
    return {"boot": boot, "cap": cap, "fps": {"model": alias, "model_fingerprint": fp,
            "layout_fingerprint": cap["layout_fingerprint"]}, "backend": hw["accelerator_kind"],
            "context": props["context_window"], "engine_version": engine["version"], "eos_token_ids": eos}


def verify_oracle(oracle, dest, cases):
    require(isinstance(oracle, dict) and oracle.get("schema") == "kitt-handoff-oracle/1"
            and isinstance(oracle.get("cases"), list) and len(oracle["cases"]) == len(cases)
            and all(oracle.get(k) == dest[k] for k in ("backend", "context", "engine_version", "eos_token_ids"))
            and oracle.get("layout_fingerprint") == dest["fps"]["layout_fingerprint"],
            "oracle backend, checkpoint/layout, context or engine version mismatch")
    eos = set(dest["eos_token_ids"])
    for case, row in zip(cases, oracle["cases"]):
        require(isinstance(row, dict) and row.get("case") == case_id(case), "oracle does not match the token cases")
        generation(row, case, eos)
    return eos


def transfer(src, dst, mode, info, count, size):
    metadata = {**info, "state_bytes": size}
    export_body = {**info, "slot": 0}
    if mode == BINARY:
        limit = size + 12 + 4096
        frame = src.request(STATE + "export-binary", json_bytes(export_body), accept=MEDIA, limit=limit)
        require(len(frame) > 12 and frame[:8] == b"KITTSTB1", "invalid binary state header")
        n, = struct.unpack_from("<I", frame, 8)
        require(1 <= n <= 4096 and len(frame) == 12 + n + size, "binary state length mismatch")
        require(object_json(frame[12:12+n]) == metadata, "binary state identity mismatch")
        return dst.request(STATE + "import-binary", frame, content_type=MEDIA)
    encoded_size = 4 * ((size + 2) // 3)
    envelope = src.json(STATE + "export", export_body, limit=encoded_size + CONTROL)
    require(all(envelope.get(k) == v for k, v in {**metadata, "tokens": count}.items()), "JSON state identity mismatch")
    encoded = envelope.get("state")
    require(isinstance(encoded, str) and len(encoded) == encoded_size, "JSON state length mismatch")
    try:
        valid = len(base64.b64decode(encoded, validate=True)) == size
    except ValueError:
        valid = False
    require(valid, "invalid JSON state encoding")
    return dst.json(STATE + "import", {**info, "state": encoded})


def qualify(src, dst, *, alias, cases, oracle, max_state, mode, allow_local):
    require(src.pin != dst.pin and src.url.netloc != dst.url.netloc, "requires two distinct pinned servers")
    local = src.loopback and dst.loopback
    require(not local or allow_local, "physical LAN gate requires a private HTTPS peer; use --allow-loopback for test only")
    a, b = discover(src, alias), discover(dst, alias)
    require(a["fps"] == b["fps"] and a["boot"] != b["boot"]
            and a["backend"] == b["backend"] and a["eos_token_ids"] == b["eos_token_ids"],
            "incompatible checkpoint/layout, backend, tokenizer, or server boot")
    eos = verify_oracle(oracle, b, cases)
    both_binary = all(p["cap"].get("binary_transport") == BINARY for p in (a, b))
    if mode == "auto":
        mode = BINARY if both_binary else "json"
    require(mode == "json" or both_binary, "both peers must advertise binary handoff")
    cap_name = "max_binary_state_bytes" if mode == BINARY else "max_state_bytes"
    caps = [p["cap"].get(cap_name) for p in (a, b)]
    require(all(integer(n, 1, MAX_STATE) for n in caps), "invalid negotiated state limit")
    cap = min(max_state, *caps)
    for case in cases:
        n, out = len(case["tokens"]), case["max_tokens"]
        require(n <= a["cap"]["max_prefill_tokens"] and n + 1 <= a["context"]
                and out <= b["cap"]["max_decode_tokens"] and n + 1 + out <= b["context"],
                "test case exceeds negotiated context")
    samples = []
    for i, (case, ref) in enumerate(zip(cases, oracle["cases"]), start=1):
        count = len(case["tokens"])
        info = {**a["fps"], "prefix_sha256": prefix_hash(case["tokens"])}
        decode = {**info, "slot": 0, **case}
        cold = dst.json(STATE + "decode", decode, status=409)
        require(isinstance(cold.get("error"), dict) and cold["error"].get("code") == "state_handoff_refused",
                f"case {i}: target did not confirm pre-transfer cache miss")
        request = {**a["fps"], "slot": 0, "tokens": case["tokens"], "anchor": case["anchor"]}
        if mode == BINARY:
            request["transport"] = BINARY
        start = time.monotonic()
        desc = src.json(STATE + "prefill", request)
        after_prefill = time.monotonic()
        size = desc.get("state_bytes")
        require(all(desc.get(k) == v for k, v in info.items()) and integer(desc.get("tokens"), count, count)
                and integer(desc.get("reused_tokens"), 0, 0) and integer(size, 1, cap),
                f"case {i}: source not cold, identity changed or state exceeds bounds")
        imported = transfer(src, dst, mode, info, count, size)
        after_transfer = time.monotonic()
        require(all(imported.get(k) == v for k, v in info.items()) and integer(imported.get("imported_tokens"), count, count),
                f"case {i}: target did not acknowledge exact state")
        actual = dst.json(STATE + "decode", decode)
        finish = time.monotonic()
        require(all(actual.get(k) == v for k, v in b["fps"].items()) and integer(actual.get("cached_tokens"), count, count)
                and integer(actual.get("prompt_tokens"), count + 1, count + 1),
                f"case {i}: target did not actually reuse entire prefix")
        require(generation(actual, case, eos) == (ref["token_ids"], ref["finish_reason"]),
                f"case {i}: raw token-ID parity failed")
        samples.append({"case": i, "state_bytes": size, "cached_tokens": count,
                        "generated_tokens": len(ref["token_ids"]), "source_prefill_ms": (after_prefill-start)*1000,
                        "export_relay_import_ms": (after_transfer-after_prefill)*1000,
                        "target_decode_wall_ms": (finish-after_transfer)*1000, "pipeline_wall_ms": (finish-start)*1000})
        # Do not certify mixed boot/config samples even if a compatible model reloaded.
        require(discover(src, alias) == a and discover(dst, alias) == b, "peer changed during the test")
    return {"schema": "kitt-handoff-hardware/1", "scope": "loopback_only" if local else "private_network_https",
            "backend": b["backend"], "engine_version": b["engine_version"], "transport": mode,
            "exact_raw_token_parity": True, "complete_prefix_reuse": True, "pre_transfer_cache_miss": True,
            "ttft_ms": None, "reason_ttft_unavailable": "raw decode response is not streamed",
            "ane_execution_verified": False,
            "p50_pipeline_wall_ms": median(s["pipeline_wall_ms"] for s in samples),
            "p50_export_relay_import_ms": median(s["export_relay_import_ms"] for s in samples),
            "samples": samples}


def probe_ane(helper, model):
    require(platform.system() == "Darwin", "Core ML helper requires macOS")
    require(helper.is_absolute() and helper.is_file() and model.is_absolute() and model.is_dir()
            and model.suffix == ".mlmodelc", "supply absolute executable and compiled Core ML model paths")
    result = subprocess.run([str(helper), str(model)], input=b"0.5 0.25 0.0 0.0\ninvalid\n",
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15)
    require(result.returncode == 0 and len(result.stdout) == 2 and result.stdout[0] <= 16
            and result.stdout[1] == 255, "helper did not return a recommendation and reject invalid input")
    return {"schema": "kitt-ane-helper-probe/1", "helper_protocol_passed": True,
            "coreml_prediction_verified": False, "ane_execution_verified": False,
            "hardware_evidence_required": "Core ML Instruments trace"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    ref = modes.add_parser("reference", help="capture a private cold GPU oracle before starting the target")
    ref.add_argument("--kitt", type=Path, required=True)
    ref.add_argument("--model-file", type=Path, required=True)
    ref.add_argument("--backend", choices=sorted(GPU), required=True)
    ref.add_argument("--ctx", type=int, required=True)
    ref.add_argument("--kv", default="f16")
    ref.add_argument("--device", action="append")
    ref.add_argument("--timeout-seconds", type=int, default=900, help="per cold reference run, 1–3600 seconds")
    run = modes.add_parser("run", help="exercise explicitly authorized disposable GPU endpoints")
    for label in ("source", "target"):
        run.add_argument(f"--{label}", required=True, help="origin with literal IP and port")
        run.add_argument(f"--{label}-id", required=True, help="out-of-band verified server ID")
        run.add_argument(f"--{label}-ca", type=Path, help="trust file for this peer's HTTPS certificate")
    run.add_argument("--model", required=True)
    run.add_argument("--oracle", type=Path, required=True)
    run.add_argument("--transport", choices=("auto", "json", "binary"), default="auto")
    run.add_argument("--max-state-mib", type=int, choices=range(1, 33), default=8)
    run.add_argument("--allow-loopback", action="store_true", help="allow a loopback-only result; not a LAN qualification")
    run.add_argument("--execute", action="store_true", required=True, help="allow sample tokens/state on the two selected peers")
    ane = modes.add_parser("ane", help="test optional helper protocol, not hardware placement")
    ane.add_argument("--helper", type=Path, required=True)
    ane.add_argument("--model", type=Path, required=True)
    for p in (ref, run):
        p.add_argument("--cases", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True, help="new output file")
    args = parser.parse_args()
    try:
        if args.mode == "ane":
            print(json.dumps(probe_ane(args.helper, args.model), indent=2))
            return 0
        require(not args.output.exists(), "output already exists")
        cases = read_cases(args.cases)
        if args.mode == "reference":
            require(integer(args.timeout_seconds, 1, 3600), "invalid reference timeout")
            # Resolve explicitly to avoid a PATH lookup when given a bare filename.
            args.kitt = args.kitt.resolve(strict=True)
            report = reference(args, cases)
        else:
            src, dst = [Endpoint(label, getattr(args, label), getattr(args, label + "_id"),
                                os.environ.get(f"KITT_HANDOFF_{label.upper()}_KEY", ""), getattr(args, label + "_ca"))
                        for label in ("source", "target")]
            report = qualify(src, dst, alias=args.model, cases=cases, oracle=read_file(args.oracle),
                             max_state=args.max_state_mib * 1024 * 1024,
                             mode=BINARY if args.transport == "binary" else args.transport, allow_local=args.allow_loopback)
        write_new(args.output, report)
        return 0
    except GateError as exc:
        parser.exit(2, f"Handoff not qualified: {exc}\n")
    except (OSError, subprocess.SubprocessError):
        parser.exit(2, "Handoff not qualified: local file, TLS setup or subprocess failure\n")


if __name__ == "__main__":
    raise SystemExit(main())
