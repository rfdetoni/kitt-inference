#!/usr/bin/env python3
"""Pinned-weight, teacher-forced Inkling 2 CPU reference/precision gate.

Generate a reference via llama-server (then stop it to reclaim RAM), or use
the JSON fixture from the exact same GGUF. Never score a different quantization.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import urllib.request

PROMPTS = ("2 + 2 =", "def add(a, b):", "A capital do Brasil é")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def post(port, path, data):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)


def make_reference(port, sha, limit):
    rows = []
    for prompt in PROMPTS:
        ids = post(port, "/tokenize", {"content": prompt, "add_special": False,
                                      "parse_special": True})["tokens"]
        result = post(port, "/completion", {"prompt": ids, "n_predict": limit,
            "temperature": 0, "top_k": 1, "cache_prompt": False,
            "n_probs": 5, "return_tokens": True, "post_sampling_probs": False})
        cont = result["tokens"]
        if not ids or not cont:
            raise ValueError("empty reference")
        rows.append({"text": prompt, "prompt": ids, "continuation": cont})
    return {"schema": "kitt-inkling-gate/1", "sha256": sha, "rows": rows}


def score(binary, model, row, precision, threads):
    start = time.monotonic()
    cmd = [str(binary), "score", "--model", str(model), "--input", "-", "--ctx", "256",
           "--cpu-kv", precision, "--threads", str(threads)]
    env = dict(os.environ, STRATA_DS_GPU="0", STRATA_PRELOAD="0")
    result = subprocess.run(cmd, input=json.dumps(row), env=env, text=True,
                           capture_output=True, check=True, timeout=600)
    data = json.loads(result.stdout)
    if len(data["argmax"]) != len(row["continuation"]) or len(data["top5"]) != len(row["continuation"]):
        raise ValueError("score length mismatch")
    if any(len(item) != 5 or not all(math.isfinite(p) for _, p in item) for item in data["top5"]):
        raise ValueError("invalid score probabilities")
    return dict(data, seconds=time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--port", type=int, help="produce reference from llama-server")
    parser.add_argument("--tokens", type=int, default=3)
    parser.add_argument("--bin", type=Path, default=Path("target/release/kitt-inference"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 32 or args.threads < 1:
        parser.error("invalid tokens or threads")
    sha = digest(args.model)
    if args.port:
        ref = make_reference(args.port, sha, args.tokens)
        args.reference.write_text(json.dumps(ref, indent=2) + "\n")
        return
    ref = json.loads(args.reference.read_text())
    if ref.get("schema") != "kitt-inkling-gate/1" or ref.get("sha256") != sha:
        parser.error("reference does not match the checkpoint SHA-256")
    if [row.get("text") for row in ref["rows"]] != list(PROMPTS):
        parser.error("reference panel mismatch")
    rows = []
    for row in ref["rows"]:
        if not row["prompt"] or not row["continuation"]:
            parser.error("empty reference row")
        scores = {p: score(args.bin, args.model, row, p, args.threads) for p in ("f16", "q8")}
        rows.append({"text": row["text"], "expected": row["continuation"], **scores})
    count = sum(len(r["expected"]) for r in rows)
    agreement = {p: sum(a == b for r in rows for a, b in zip(r[p]["argmax"], r["expected"]))
                 for p in ("f16", "q8")}
    precision_agreement = sum(a == b for r in rows for a, b in zip(r["f16"]["argmax"], r["q8"]["argmax"]))
    report = {"sha256": sha, "positions": count, "llama_agreement": agreement,
              "q8_f16_agreement": precision_agreement, "rows": rows}
    data = json.dumps(report, indent=2)
    print(data)
    if args.json_out:
        args.json_out.write_text(data + "\n")
    # This small panel is a correctness gate, not a general quality or performance claim.
    if any(x != count for x in (*agreement.values(), precision_agreement)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
