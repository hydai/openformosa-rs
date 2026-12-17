"""Check benchmark pairing and comparison rules without downloading weights."""

import io
import json
import unittest
from contextlib import contextmanager, redirect_stdout
from unittest.mock import patch

from reference import compare_demos as demo


def pair(i, a, b):
    return {
        "round": i,
        "torch": {"ms": a, "result": ["text", 8]},
        "rust": {"ms": b, "result": ["text", 8]},
    }


class ComparisonTests(unittest.TestCase):
    def test_medians_and_slowdown(self):
        result = demo.summarize([pair(0, 5, 4), pair(1, 7, 12)])
        self.assertEqual((result["torch_ms"], result["rust_ms"]), (6, 8))
        self.assertEqual(result["ratio"], 0.75)
        self.assertEqual(result["rust_faster_pairs"], 1)

    def test_mismatched_output_or_work_is_not_a_speedup(self):
        for value in (["different", 8], ["text", 7], 41280):
            rows = [pair(0, 20, 1), pair(1, 20, 1)]
            rows[1]["rust"]["result"] = value
            result = demo.summarize(rows)
            self.assertFalse(result["matched"])
            self.assertIsNone(result["ratio"])
            self.assertIsNone(result["rust_faster_pairs"])

    def test_incomplete_or_invalid_samples(self):
        for rows in ([], [pair(0, 1, 1)], [pair(0, 1, 1), pair(2, 1, 1)]):
            with self.assertRaises(ValueError):
                demo.summarize(rows)
        for duration in (float("nan"), float("inf"), -1, 0):
            with self.assertRaises(ValueError):
                demo.summarize([pair(0, 1, duration), pair(1, 2, 3)])

    def test_alternating_order_and_warmup_exclusion(self):
        calls = []

        @contextmanager
        def stub(cmd):
            def request():
                calls.append(cmd[-1])
                return {"ms": 900 if len(calls) <= 4 else 5, "result": 42}

            yield request

        out = io.StringIO()
        with patch.object(demo, "resident", stub), redirect_stdout(out):
            demo.bench("flash", "gpu", 2, 4)
        self.assertEqual(calls, ["mps", "metal", "metal", "mps"] * 3)
        summary = json.loads(out.getvalue().splitlines()[-1])["summary"]
        self.assertEqual(summary["rounds"], 4)
        self.assertEqual(summary["torch_range"], [5, 5])
        self.assertEqual(summary["rust_range"], [5, 5])
