#!/usr/bin/env python3
"""Small host-verified API task panel. This is not a full KITT Agent benchmark."""
import argparse
import ast
import json
import os
import re
import sys
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", required=True, help="exact loaded alias from /v1/models")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--json-out")
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout <= 0:
        parser.error("repeats and timeout must be positive")
    base = args.base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if os.environ.get("KITT_INFERENCE_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["KITT_INFERENCE_API_KEY"]

    def call(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(base + path, body, headers=headers)
        with urllib.request.urlopen(req, timeout=args.timeout) as conn:
            return json.load(conn)

    models = call("/models")["data"]
    if not any(m["id"] == args.model and m.get("loaded", True) for m in models):
        parser.error("model is not the loaded exact alias")

    def chat(messages, **extra):
        return call("/chat/completions", {"model": args.model,
                    "messages": messages, "temperature": 0, "max_tokens": 128,
                    "enable_thinking": False, **extra})

    def ask(text, **extra):
        return chat([{"role": "user", "content": text}], **extra)

    def message(response):
        return response["choices"][0]["message"]

    def schema():
        response = ask("Return a JSON object with the integer sum of 17 and 25 as result.",
            response_format={"type": "json_schema", "json_schema": {"name": "answer",
                "strict": True, "schema": {"type": "object", "required": ["result"],
                "additionalProperties": False, "properties": {"result": {"type": "integer"}}}}})
        return json.loads(message(response)["content"]) == {"result": 42}, [response]

    def code():
        response = ask("Write only Python source for a function add(a, b) returning a + b. No explanation.")
        source = message(response)["content"].strip()
        fenced = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", source, re.S)
        if fenced:
            source = fenced[1]
        # AST equality checks the requested implementation without executing untrusted code.
        expected = ast.dump(ast.parse("def add(a, b):\n    return a + b\n"))
        return ast.dump(ast.parse(source)) == expected, [response]

    def tool_roundtrip():
        tools = [{"type": "function", "function": {"name": "lookup",
                  "description": "Look up the secret value under a key.",
                  "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                                 "required": ["key"], "additionalProperties": False}}}]
        messages = [{"role": "user", "content": "Use lookup to retrieve the secret value for key alpha. Then reply only with the value."}]
        response = chat(messages, tools=tools)
        assistant = message(response)
        calls = assistant.get("tool_calls", [])
        if response["choices"][0]["finish_reason"] != "tool_calls" or len(calls) != 1:
            return False, [response]
        action = calls[0]["function"]
        if action["name"] != "lookup" or json.loads(action["arguments"]) != {"key": "alpha"}:
            return False, [response]
        # Only the exact, local, synthetic read is authorized by this fixture.
        secret = "cobalt-731"
        messages.extend([assistant, {"role": "tool", "tool_call_id": calls[0]["id"],
                                    "name": "lookup", "content": secret}])
        second = chat(messages, tools=tools)
        return message(second)["content"].strip() == secret, [response, second]

    rows = []
    start = time.perf_counter()
    for _ in range(args.repeats):
        for task in (schema, code, tool_roundtrip):
            begin = time.perf_counter()
            try:
                ok, replies = task()
                row = {"task": task.__name__, "passed": ok, "requests": len(replies),
                       "prompt_tokens": sum(r.get("usage", {}).get("prompt_tokens", 0) for r in replies),
                       "completion_tokens": sum(r.get("usage", {}).get("completion_tokens", 0) for r in replies),
                       "timings": [r.get("timings") for r in replies]}
            except (ValueError, KeyError, IndexError, TypeError, OSError, SyntaxError) as err:
                row = {"task": task.__name__, "passed": False, "error": str(err)[:300]}
            row["seconds"] = time.perf_counter() - begin
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), file=sys.stderr)
    elapsed = time.perf_counter() - start
    passed = sum(r["passed"] for r in rows)
    report = {"scope": "synthetic host-verified HTTP panel, not full Agent benchmark",
              "model": args.model, "passed": passed, "total": len(rows),
              "seconds": elapsed, "tasks_per_minute": passed * 60 / elapsed, "tasks": rows}
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as output:
            output.write(result + "\n")
    print(result)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
