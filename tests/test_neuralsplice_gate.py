import copy
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import neuralsplice_gate as gate


def frame(obj):
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


class GateTest(unittest.TestCase):
    def test_counter_semantics(self):
        self.assertEqual(gate.counts({}, {"prompt_n": 600, "cache_n": 400}), (1000, 400, "timings"))
        self.assertEqual(gate.counts({"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 200}}, {}), (None, None, None))
        self.assertEqual(gate.counts({"prompt_tokens": 300}, {"prompt_n": 600, "cache_n": 400}), (None, None, None))

    def test_stream(self):
        body = frame({"choices": [{"delta": {"content": "hello"}}]}) + frame({"choices": [{"finish_reason": "stop"}], "usage": {"completion_tokens": 1}, "timings": {"prompt_n": 600, "cache_n": 400}})
        row, content = gate.collect(io.BytesIO(body + b"data: [DONE]\n\n"), 0, now=lambda: 1)
        self.assertEqual(content, "hello")
        self.assertEqual(row["prompt_tokens"], 1000)
        with self.assertRaises(ValueError):
            gate.collect(io.BytesIO(body), 0, now=lambda: 1)

    def test_comparison_rejects_missing_or_unmatched_cache_and_schema(self):
        a = {"schema": 1, "label": "A", "model": "fixture", "workload_sha256": gate.digest(gate.WORKLOADS), "repeats": 1, "max_tokens": 16,
             "rows": [dict(rep=0, workload=w, digest="same", schema_valid=True, completion_tokens=3, cached_tokens=1,
                           prompt_tokens=10, ttft_ms=1, wall_ms=10) for w in gate.WORKLOADS]}
        b = copy.deepcopy(a)
        for row in b["rows"]:
            row["wall_ms"] = 5
        self.assertTrue(gate.compare(a, b)["candidate_no_domain_regression"])
        b["rows"][0]["cached_tokens"] = 2
        self.assertFalse(gate.compare(a, b)["candidate_no_domain_regression"])
        b["rows"][0]["cached_tokens"] = 1
        b["rows"][1]["schema_valid"] = False
        self.assertFalse(gate.compare(a, b)["text_and_structure_parity"])
        b["rows"].pop()
        with self.assertRaises(ValueError):
            gate.compare(a, b)


if __name__ == "__main__":
    unittest.main()
