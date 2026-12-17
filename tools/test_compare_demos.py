"""Check benchmark pairing and comparison rules without downloading weights."""

import io
import json
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from itertools import pairwise
from unittest.mock import patch

from reference import compare_demos as demo
from reference import flash_profile as flash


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


class FlashProfileTests(unittest.TestCase):
    def test_balanced_positions_and_neighbours(self):
        for count in (3, 5):
            schedule = list(flash.orders(list(range(count))))
            self.assertEqual(len(schedule), count * 2)
            for column in zip(*schedule):
                self.assertEqual(Counter(column), {k: 2 for k in range(count)})
            pairs = Counter(pair for order in schedule for pair in pairwise(order))
            self.assertEqual(pairs, {(a, b): 2 for a in range(count)
                                     for b in range(count) if a != b})

    def test_event_timing_and_dispatch(self):
        sample = dict(ms=10, setup_ms=.5, at_ms=[3, 4, 5, 7, 9], result=list("abcde"),
                      frames=[[7]] * 5, ctc=[[7]] * 5,
                      timing=[dict(gpu_ms=1, wait_ms=1.2, encode_ms=.1, tensor_dispatches=0)] * 5)
        flash.check("fresh", sample, sample)
        stats = flash.metrics(sample)
        self.assertEqual((stats["first_ms"], stats["rest_ms"], stats["step_5_ms"]), (3, 7, 2))
        self.assertEqual(stats["gpu_ms"], 5)
        with self.assertRaises(ValueError):
            flash.metrics(sample | {"setup_ms": 7})
        self.assertAlmostEqual(stats["first_host_wait_ms"], .2)
        for key in ("frames", "ctc", "result"):
            with self.assertRaises(ValueError):
                flash.check("reset", sample | {key: [0] * 5}, sample)
        with self.assertRaises(ValueError):
            flash.check("tensor", sample, sample)
        for times in ([1], [1, 4, 3, 5, 6], [1, 2, 3, 4, 11], [1, 2, 3, 4, float("nan")]):
            with self.assertRaises(ValueError):
                flash.metrics(sample | {"at_ms": times})

    def test_ordinary_metal_delta(self):
        row = dict(mps=dict(ms=10), fresh=dict(ms=11), metal=dict(ms=8))
        differences = flash.summary([row])["paired"]
        self.assertEqual(differences["metal-fresh"], {"ms": -3, "faster": 1})
        self.assertEqual(differences["metal-mps"]["ms"], -2)

    def test_optimization_deltas_and_device_dispatch(self):
        row = dict(mps=dict(ms=10), fresh=dict(ms=11), tensor=dict(ms=9),
                   tensor_pool=dict(ms=7), tensor_auto=dict(ms=6))
        differences = flash.summary([row])["paired"]
        self.assertEqual(differences["tensor_pool-tensor"]["ms"], -2)
        self.assertEqual(differences["tensor_auto-tensor_pool"]["ms"], -1)
        self.assertEqual(differences["tensor_auto-fresh"]["ms"], -5)
        sample = dict(result=list("abcde"), frames=[[7]] * 5, ctc=[[7]] * 5,
                      timing=[dict(tensor_dispatches=0)] * 5)
        with self.assertRaises(ValueError):
            flash.check("tensor_auto", sample, sample)
        sample["timing"][1] = dict(tensor_dispatches=46)
        flash.check("tensor_auto", sample, sample)

    def test_paired_differences_are_not_differences_of_medians(self):
        rows = [dict(fresh=dict(ms=f), reset=dict(ms=r), mps=dict(ms=10))
                for f, r in [(10, 8), (20, 21), (22, 9)]]
        summary = flash.summary(rows)
        self.assertEqual(summary["timings"]["fresh"]["p95_ms"], 22)
        self.assertEqual(summary["paired"]["reset-fresh"], {"ms": -2, "faster": 2})
