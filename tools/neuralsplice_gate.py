#!/usr/bin/env python3
"""Compare sequential, resident KITT Inference servers on fixed agent workloads.

Capture each arm independently to avoid competing for VRAM. Text/structure parity
is not raw token-ID parity; only report a measured advantage, never certify a backend.
"""
import argparse
import hashlib
import http.client
import json
import os
import statistics
import time
from pathlib import Path

WORKLOADS = {
    "edit": {"messages": [{"role": "user", "content": "Rewrite only the return line of this function with an early guard.\n"
                          "def count(xs):\n    if xs is None:\n        return 0\n    return len(xs)\n"
                          "Return the entire function, preserving the signature."}]},
    "structured": {"messages": [{"role": "user", "content": 'Return JSON with operation="probe" and path="src/main.rs".'}],
                   "response_format": {"type": "json_schema", "json_schema": {"name": "action", "strict": True,
                       "schema": {"type": "object", "properties": {"operation": {"type": "string", "enum": ["probe"]},
                       "path": {"type": "string", "enum": ["src/main.rs"]}}, "required": ["operation", "path"],
                       "additionalProperties": False}}}},
    "reasoning": {"messages": [{"role": "user", "content": "Explain in two sentences why memoizing an impure function is unsafe."}]},
}
MAX_FRAME = 1024 * 1024
MAX_STREAM = 32 * MAX_FRAME


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def counts(usage, timings):
    valid = lambda x: type(x) is int and 0 <= x <= 10**9
    total = usage.get("prompt_tokens")
    detail = usage.get("prompt_tokens_details") or {}
    cached = detail.get("cached_tokens") if isinstance(detail, dict) else None
    if valid(total) and valid(cached):
        return (total, cached, "usage") if cached <= total else (None, None, None)
    uncached, native_cached = timings.get("prompt_n"), timings.get("cache_n")
    if valid(uncached) and valid(native_cached):
        native_total = uncached + native_cached
        if (not valid(total) or total == native_total) and (not valid(cached) or cached == native_cached):
            return native_total, native_cached, "timings"
    return None, None, None


def collect(response, started, now=time.monotonic):
    text, reasoning, finish, usage, timings = [], [], None, {}, {}
    ttft = None
    seen = 0
    done = False
    while line := response.readline(MAX_FRAME + 1):
        seen += len(line)
        if len(line) > MAX_FRAME or seen > MAX_STREAM:
            raise ValueError("SSE response exceeds benchmark budget")
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            break
        event = json.loads(payload)
        if event.get("error"):
            raise ValueError("provider returned an error")
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        if isinstance(event.get("timings"), dict):
            timings = event["timings"]
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("multi-choice response not supported")
            delta = choice.get("delta") or {}
            if delta.get("tool_calls"):
                raise ValueError("unexpected tool call")
            for key, buffer in (("content", text), ("reasoning_content", reasoning)):
                value = delta.get(key)
                if value:
                    if not isinstance(value, str):
                        raise ValueError("invalid SSE delta")
                    if ttft is None:
                        ttft = (now() - started) * 1000
                    buffer.append(value)
            finish = choice.get("finish_reason") or finish
    if not done or finish not in {"stop", "length"} or ttft is None:
        raise ValueError("incomplete generation")
    wall_ms = (now() - started) * 1000
    total, cached, source = counts(usage, timings)
    generated = usage.get("completion_tokens", timings.get("predicted_n"))
    if type(generated) is not int or not 0 < generated <= 10**9:
        generated = None
    content = "".join(text)
    return {"digest": digest([content, "".join(reasoning), finish]), "finish": finish,
            "ttft_ms": ttft, "wall_ms": wall_ms, "completion_tokens": generated,
            "prompt_tokens": total, "cached_tokens": cached, "count_source": source}, content


def capture(port, model, label, repeats, n):
    result = []
    key = os.environ.get("KITT_INFERENCE_API_KEY")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    for rep in range(repeats):
        for name, workload in WORKLOADS.items():
            body = {**workload, "model": model, "temperature": 0, "max_tokens": n, "stream": True,
                    "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
            try:
                started = time.monotonic()
                conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
                res = conn.getresponse()
                if res.status != 200:
                    raise ValueError(f"provider HTTP {res.status}")
                row, content = collect(res, started)
            finally:
                conn.close()
            if name == "structured":
                row["schema_valid"] = json.loads(content) == {"operation": "probe", "path": "src/main.rs"}
            result.append({"rep": rep, "workload": name, **row})
    return {"schema": 1, "label": label, "model": model, "workload_sha256": digest(WORKLOADS),
            "repeats": repeats, "max_tokens": n, "rows": result}


def compare(a, b):
    for key in ("schema", "model", "workload_sha256", "repeats", "max_tokens"):
        if a[key] != b[key]:
            raise ValueError(f"incompatible captures: {key}")
    def index(report):
        rows = {(r["rep"], r["workload"]): r for r in report["rows"]}
        if len(rows) != len(report["rows"]) or set(rows) != {(i, w) for i in range(report["repeats"]) for w in WORKLOADS}:
            raise ValueError("incomplete or duplicate samples")
        return rows
    left, right = index(a), index(b)
    parity = all(x["digest"] == right[k]["digest"]
                 and (k[1] != "structured" or x["schema_valid"] and right[k]["schema_valid"])
                 for k, x in left.items())
    counts_match = all(x["completion_tokens"] is not None and x["completion_tokens"] == right[k]["completion_tokens"]
                       for k, x in left.items())
    domains = {}
    for domain in WORKLOADS:
        pairs = [(x, right[k]) for k, x in left.items() if k[1] == domain]
        # Match exact counts, not only a warm/cold boolean: otherwise a larger
        # cache hit might be mislabeled as a decode-controller improvement.
        comparable = all(x["cached_tokens"] is not None and x["prompt_tokens"] is not None
                         and (x["cached_tokens"], x["prompt_tokens"]) == (y["cached_tokens"], y["prompt_tokens"])
                         for x, y in pairs)
        ratio = statistics.median(x["wall_ms"] / y["wall_ms"] for x, y in pairs)
        domains[domain] = {"wall_speedup": ratio, "cache_class_matched": comparable,
                           "candidate_p50_ttft_ms": statistics.median(y["ttft_ms"] for _, y in pairs)}
    measured = all(x["cache_class_matched"] for x in domains.values())
    return {"text_and_structure_parity": parity, "raw_token_parity": None,
            "completion_counts_match": counts_match, "matched_cache_observed": measured, "domains": domains,
            "candidate_no_domain_regression": parity and counts_match and measured and all(x["wall_speedup"] >= 1 for x in domains.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--port", type=int, default=8080)
    c.add_argument("--model", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--repeats", type=int, choices=range(1, 21), default=5)
    c.add_argument("--max-tokens", type=int, choices=range(1, 513), default=128)
    c.add_argument("--output", type=Path, required=True)
    d = sub.add_parser("compare")
    d.add_argument("baseline", type=Path)
    d.add_argument("candidate", type=Path)
    args = p.parse_args()
    try:
        if args.mode == "capture":
            if not 1 <= args.port <= 65535 or args.output.exists():
                raise ValueError("valid port and a new output path required")
            report = capture(args.port, args.model, args.label, args.repeats, args.max_tokens)
            with args.output.open("x", encoding="utf-8") as output:
                json.dump(report, output, ensure_ascii=False, indent=2)
            return 0
        report = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
        print(json.dumps(report, indent=2))
        return 0 if report["candidate_no_domain_regression"] else 1
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        p.exit(2, f"Benchmark unavailable: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
