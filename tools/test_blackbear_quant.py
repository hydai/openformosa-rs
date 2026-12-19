"""Validate D116 scheduling and quality gates without Metal or local speech."""
import json
from pathlib import Path
import tempfile
import unittest

from reference import blackbear_quant as quant


def trials():
    return [
        dict(variant=variant, round=turn, slot=slot, event=event, steps=steps,
             ids="same", text="same", decoder_ms=ms, token_gpu_ms=ms-10)
        for turn in range(4)
        for slot, (variant, ms) in enumerate(zip(
            ("Control", "Int8", "Int8", "Control"), (101, 80, 81, 100)))
        for event, steps in (("partial", 14), ("final", 35))
    ]


def clips():
    records = []
    for index in range(30):
        for variant in (("Int8", "Control") if index % 2 else ("Control", "Int8")):
            events = [dict(final=j == 7, ids="a", committed="ok", partial="same",
                           first="same", rows=8, host_ms=100, steps=8 + int(index*8+j < 89))
                      for j in range(8)]
            records.append(dict(name=f"test-{index}", variant=variant, ok=True,
                                memory_bytes=1024, events=events))
    return records


class QuantTests(unittest.TestCase):
    def test_replay_requires_both_directions_beyond_control_noise(self):
        rows = trials()
        result = quant.fixed(rows, "Int8")
        self.assertEqual(result["partial"]["saved_ms"], [21, 19])
        self.assertTrue(result["final"]["passed"])
        for row in rows:
            if row["slot"] == 2:
                row["decoder_ms"] = 99
        self.assertFalse(quant.fixed(rows, "Int8")["partial"]["passed"])
        rows[0]["slot"] = 1
        with self.assertRaisesRegex(ValueError, "order"):
            quant.fixed(rows, "Int8")

    def test_different_tokens_suppress_replay_speed(self):
        rows = trials()
        rows[2]["ids"] = "changed"
        result = quant.fixed(rows, "Int8")
        self.assertFalse(result["partial"]["matched"])
        self.assertNotIn("saved_ms", result["partial"])
        rows[6]["text"] = "changed"
        with self.assertRaisesRegex(ValueError, "unstable FP32"):
            quant.fixed(rows, "Int8")

    def test_same_final_does_not_hide_partial_or_token_drift(self):
        rows = clips()
        self.assertTrue(quant.corpus(rows, "Int8")["passed"])
        rows[1]["events"][1]["partial"] = "changed"
        rows[2]["events"][2]["ids"] = "changed"
        report = quant.corpus(rows, "Int8")
        self.assertFalse(report["passed"])
        self.assertEqual(report["totals"]["changed_clips"], 2)
        self.assertEqual(report["totals"]["changed_finals"], 0)
        rows[1]["events"][-1]["committed"] = "changed"
        with self.assertRaisesRegex(ValueError, "inconsistent final"):
            quant.corpus(rows, "Int8")
        rows[1]["ok"] = False
        self.assertEqual(quant.corpus(rows, "Int8")["totals"]["changed_finals"], 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            quant.corpus(rows[:-1], "Int8")

    def test_prefill_only_explains_drift_after_a_changed_prefix(self):
        rows = clips()
        events = rows[1]["events"]
        events[2]["first"] = "different"
        with self.assertRaisesRegex(ValueError, "prefill"):
            quant.corpus(rows, "Int8")
        events[1]["committed"] = "different"
        self.assertFalse(quant.corpus(rows, "Int8")["passed"])
        events[-2]["committed"] = events[-1]["first"] = "different"
        with self.assertRaisesRegex(ValueError, "prefill"):
            quant.corpus(rows, "Int8")

    def test_count_both_weights_and_group_scales(self):
        n = 87 * 1536 * 5120
        header = dict(tensor_ops=True, device="metal:test", revision="pinned",
                      pack=dict(group=32, original_mlp_bytes=4*n, extra_bytes=n+n//8,
                                gpu_ms=10, host_ms=44),
                      before_bytes=1000, after_bytes=1000+n+n//8, expand_gpu_ms=[3]*5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment"

            def report():
                rows = trials() + clips()
                for row in rows:
                    if row["variant"] != "Control":
                        row["variant"] = header["pack"].get("variant", "Int8")
                path.write_text("\n".join(map(json.dumps, [header] + rows)),
                                encoding="utf-8")
                return quant.summarize(path)

            self.assertTrue(report()["passed"])
            self.assertAlmostEqual(report()["extra_mib"], 734.0625)
            header["pack"].update(variant="Int4", extra_bytes=n//2+n//8)
            self.assertTrue(report()["passed"])
            header["pack"]["extra_bytes"] = n
            with self.assertRaisesRegex(ValueError, "allocation"):
                report()
