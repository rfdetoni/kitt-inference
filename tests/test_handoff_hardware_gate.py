import base64
from contextlib import contextmanager
import http.server
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import handoff_hardware_gate as gate

LAYOUT = "a" * 64
MODEL_FP = "sha256:" + "b" * 64
A = {"tokens": [1, 2, 3], "anchor": 4, "max_tokens": 3}
B = {"tokens": [7, 2], "anchor": 4, "max_tokens": 3}
STATE = b"KITTPC02\0model-state-fixture"
KEY = "endpoint-admin-" * 3


def oracle(cases):
    return {"schema": "kitt-handoff-oracle/1", "backend": "cuda", "context": 128,
            "engine_version": "0.1.4", "layout_fingerprint": LAYOUT, "eos_token_ids": [99],
            "cases": [{"case": gate.case_id(case), "token_ids": [5, 99], "finish_reason": "eos"} for case in cases]}


@contextmanager
def mock_node(pin, *, binary=True, fault=None):
    cap = {"protocol": "kitt-state/1", "owner": "admin", "slots": 1,
           "raw_prefill": True, "raw_decode": True, "max_state_bytes": 64,
           "max_prefill_tokens": 127, "max_decode_tokens": 256, "layout_fingerprint": LAYOUT}
    if binary:
        cap.update(binary_transport=gate.BINARY, max_binary_state_bytes=128)
    fps = {"model": "fixture", "model_fingerprint": MODEL_FP, "layout_fingerprint": LAYOUT}
    calls = []
    attempts = set()
    imported = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, content, media="application/json"):
            if media == "application/json":
                content = gate.json_bytes(content)
            self.send_response(code)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            self.dispatch({})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers["Content-Type"] == gate.MEDIA:
                n, = struct.unpack_from("<I", raw, 8)
                assert raw[:8] == b"KITTSTB1" and raw[12+n:] == STATE
                request = json.loads(raw[12:12+n])
            else:
                request = json.loads(raw)
            self.dispatch(request)

        def dispatch(self, r):
            assert self.headers["Authorization"] == "Bearer " + KEY + pin
            calls.append(self.path)
            if self.path == "/props":
                return self.reply(200, {"provider": "kitt-inference", "api_version": 1,
                    "loaded_model": "fixture", "server_id": pin, "boot_id": pin+"-boot",
                    "model_fingerprint": MODEL_FP, "context_window": 128, "kitt_state_handoff": cap})
            if self.path == "/v1/oecp/capabilities":
                return self.reply(200, {"engine": {"name": "kitt-inference", "version": "0.1.4",
                    "server_id": pin, "boot_id": pin+"-boot"},
                    "hardware": {"accelerator_kind": "cpu" if fault == "cpu" else "cuda"},
                    "models": [{"model_id": "fixture", "model_fingerprint": MODEL_FP,
                                "tokenizer": {"eos_token_ids": [99]}, "kitt_state_handoff": cap}]})
            if self.path == gate.STATE + "prefill":
                prefix = gate.prefix_hash(r["tokens"])
                if binary:
                    assert r.get("transport") == gate.BINARY
                attempts.add(prefix)
                return self.reply(200, {**fps, "prefix_sha256": prefix, "tokens": len(r["tokens"]),
                          "state_bytes": len(STATE), "reused_tokens": int(fault == "warm_source")})
            prefix = r["prefix_sha256"]
            if self.path.startswith(gate.STATE + "export"):
                assert prefix in attempts
                m = {**fps, "prefix_sha256": prefix, "state_bytes": len(STATE)}
                if self.path.endswith("-binary"):
                    header = gate.json_bytes(m)
                    content = b"KITTSTB1" + struct.pack("<I", len(header)) + header + STATE
                    return self.reply(200, content[:-1] if fault == "truncated" else content, gate.MEDIA)
                return self.reply(200, {**m, "tokens": 3 if prefix == gate.prefix_hash(A["tokens"]) else 2,
                                "state": base64.b64encode(STATE).decode()})
            count = 3 if prefix == gate.prefix_hash(A["tokens"]) else 2
            if self.path.startswith(gate.STATE + "import"):
                if self.path == gate.STATE + "import":
                    assert base64.b64decode(r["state"]) == STATE
                imported.add(prefix)
                return self.reply(200, {**fps, "prefix_sha256": prefix, "imported_tokens": count})
            if self.path == gate.STATE + "decode":
                if prefix not in imported and fault != "warm_target":
                    return self.reply(409, {"error": {"code": "state_handoff_refused"}})
                return self.reply(200, {**fps, "cached_tokens": count - int(fault == "cache_miss"),
                    "prompt_tokens": count + 1, "token_ids": [6 if fault == "parity" else 5, 99],
                    "finish_reason": "eos", "text": "PRIVATE RESPONSE CONTENT"})
            raise AssertionError("unexpected HTTP route")

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield gate.Endpoint(pin, f"http://127.0.0.1:{server.server_port}", pin, KEY+pin), calls
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class HandoffTest(unittest.TestCase):
    def qualify(self, source, target, **kwargs):
        return gate.qualify(source, target, alias="fixture", cases=[A, B], oracle=oracle([A, B]),
                            max_state=1024**2, mode="auto", allow_local=True, **kwargs)

    def test_both_wire_variants_and_report_redaction(self):
        for binary in (True, False):
            with self.subTest(binary=binary), mock_node("a", binary=binary) as (a, ac), mock_node("b", binary=binary) as (b, bc):
                report = self.qualify(a, b)
                self.assertEqual(report["transport"], gate.BINARY if binary else "json")
                self.assertEqual(report["scope"], "loopback_only")
                self.assertTrue(report["exact_raw_token_parity"])
                self.assertTrue(report["complete_prefix_reuse"])
                self.assertIsNone(report["ttft_ms"])
                self.assertFalse(report["ane_execution_verified"])
                self.assertEqual([s["cached_tokens"] for s in report["samples"]], [3, 2])
                self.assertEqual(bc.count(gate.STATE + "decode"), 4)
                self.assertEqual(ac.count(gate.STATE + ("export-binary" if binary else "export")), 2)
                serialized = json.dumps(report)
                self.assertNotIn("PRIVATE RESPONSE CONTENT", serialized)
                self.assertNotIn("token_ids", serialized)
                self.assertNotIn("prefix_sha256", serialized)
                self.assertNotIn(KEY, serialized)

    def test_invalid_hardware_or_parity_cannot_qualify(self):
        failures = {"cpu": "no consistent GPU", "warm_target": "HTTP 200",
                    "cache_miss": "did not actually reuse", "parity": "raw token-ID parity"}
        for fault, msg in failures.items():
            with self.subTest(fault=fault), mock_node("a") as (a, _), mock_node("b", fault=fault) as (b, _):
                with self.assertRaisesRegex(gate.GateError, msg):
                    self.qualify(a, b)

    def test_failed_binary_does_not_replay_in_json(self):
        with mock_node("a", fault="truncated") as (a, ac), mock_node("b") as (b, bc):
            with self.assertRaisesRegex(gate.GateError, "binary state length"):
                self.qualify(a, b)
            self.assertNotIn(gate.STATE + "import-binary", bc)
            self.assertNotIn(gate.STATE + "export", ac)

    def test_gate_requires_unseen_state_and_matching_reference_before_import(self):
        with mock_node("a", fault="warm_source") as (a, ac), mock_node("b") as (b, _):
            with self.assertRaisesRegex(gate.GateError, "source not cold"):
                self.qualify(a, b)
            self.assertNotIn(gate.STATE + "export-binary", ac)
            bad = {**oracle([A, B]), "layout_fingerprint": "c"*64}
            with self.assertRaisesRegex(gate.GateError, "oracle backend"):
                gate.qualify(a, b, alias="fixture", cases=[A, B], oracle=bad,
                             max_state=1024**2, mode="auto", allow_local=True)

    def test_cli_requires_explicit_mutation_and_marks_loopback(self):
        with tempfile.TemporaryDirectory() as d, mock_node("a") as (a, ac), mock_node("b") as (b, _):
            root = Path(d)
            gate.write_new(root/"cases.json", [A, B])
            gate.write_new(root/"oracle.json", oracle([A, B]))
            argv = [sys.executable, str(ROOT/"tools"/"handoff_hardware_gate.py"), "run",
                    "--source", a.origin, "--source-id", a.pin, "--target", b.origin, "--target-id", b.pin,
                    "--model", "fixture", "--oracle", str(root/"oracle.json"), "--cases", str(root/"cases.json"),
                    "--output", str(root/"report.json")]
            env = {**os.environ, "KITT_HANDOFF_SOURCE_KEY": a.key, "KITT_HANDOFF_TARGET_KEY": b.key}
            for more in ([], ["--execute"]):
                p = subprocess.run(argv+more, env=env, capture_output=True, timeout=10)
                self.assertEqual(p.returncode, 2)
                self.assertFalse((root/"report.json").exists())
            self.assertFalse(ac)
            p = subprocess.run(argv+["--execute", "--allow-loopback"], env=env, capture_output=True, timeout=10)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(gate.read_file(root/"report.json")["scope"], "loopback_only")

    def test_plaintext_non_loopback_and_non_lan_are_rejected(self):
        for origin in ("http://192.168.0.3:8443", "https://8.8.8.8:443", "https://router.local:8443",
                       "http://127.0.0.1:8080/proxy", "https://name@192.168.0.3:8443"):
            with self.subTest(origin=origin), self.assertRaises(gate.GateError):
                gate.Endpoint("p", origin, "id", KEY)
        self.assertFalse(gate.Endpoint("p", "https://192.168.0.3:8443", "id", KEY).loopback)

    def test_reference_invokes_gpu_oracle_and_never_accepts_cpu(self):
        args = type("Args", (), dict(kitt=Path("/kitt"), model_file=Path("/model.gguf"), backend="cuda",
                                    ctx=128, kv="f16", device=None, timeout_seconds=900))()
        output = {"schema": "kitt-reference/1", "backend": "cuda", "context": 128, "drafts": False,
                  "cached_tokens": 0, "temperature": 0, "prompt_tokens": 4, "engine_version": "0.1.4",
                  "handoff_layout_fingerprint": LAYOUT, "eos_token_ids": [99], "token_ids": [5, 99],
                  "finish_reason": "eos"}
        for backend in ("cpu", "cuda"):
            with patch.object(gate.subprocess, "run", return_value=subprocess.CompletedProcess([], 0,
                              stdout=gate.json_bytes({**output, "backend": backend}))) as ref:
                if backend == "cpu":
                    with self.assertRaisesRegex(gate.GateError, "cold, matched native GPU"):
                        gate.reference(args, [A])
                else:
                    self.assertEqual(gate.reference(args, [A]), oracle([A]))
                    self.assertIn("--gpu", ref.call_args.args[0])
                    self.assertIn("--handoff-layout-fingerprint", ref.call_args.args[0])
                    self.assertEqual(json.loads(ref.call_args.kwargs["input"])["prompt"], [1, 2, 3, 4])

    def test_unsupported_ane_is_not_a_pass(self):
        with patch.object(gate.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(gate.GateError, "requires macOS"):
                gate.probe_ane(Path("/helper"), Path("/model.mlmodelc"))
        with tempfile.TemporaryDirectory() as d, patch.object(gate.platform, "system", return_value="Darwin"):
            helper, model = Path(d)/"helper", Path(d)/"model.mlmodelc"
            helper.touch()
            model.mkdir()
            with patch.object(gate.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=b"\x04\xff")):
                report = gate.probe_ane(helper, model)
            self.assertTrue(report["helper_protocol_passed"])
            self.assertFalse(report["ane_execution_verified"])


if __name__ == "__main__":
    unittest.main()
