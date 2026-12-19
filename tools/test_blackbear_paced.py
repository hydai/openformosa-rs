"""Synthetic real-time replay with two partials and a simultaneous EOF per clip."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reference import blackbear_paced as paced
from reference.blackbear_profile import PER_MS, STEP_NS


def playback(turn, tag, service):
    for slot in range(30):
        name = f"clip-{(slot + 7 * turn) % 30:02}"
        base = (turn * 30 + slot) * 2 * STEP_NS
        events = []
        for index, steps in enumerate((1, 2, 9)):
            due = base + min(2, index + 1) * STEP_NS
            start = due if index != 2 else events[-1]["end_ns"]
            timing = dict(tensor_dispatches=1, split_attention_calls=0,
                          gpu_ms=1, wait_ms=1, encode_ms=0)
            events.append(dict(due_ns=due, start_ns=start, end_ns=start + service * PER_MS,
                               steps=steps, rows=min(index + 1, 2) * 8,
                               partial="a"*64, committed="b"*64,
                               prefetch_calls=0, int8_mlp_calls=87*(steps-1) if tag[0] == "b" else 0,
                               reused_rows=26 if tag[0] == "c" and index == 1 else 0,
                               encoder=timing, decoder=timing))
        yield dict(name=name, mode="Incremental", ok=True, slot=slot, round=turn,
                   base_ns=base, timeline="Continuous", memory=dict(peak_bytes=2**20),
                   events=events)


def save(path, data):
    path.write_text("\n".join(map(json.dumps, data)), encoding="utf-8")


class PacedTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.reference = json.dumps(dict(revision="pin", cases={
            f"clip-{i:02}": dict(samples=20480, text_sha256="b"*64) for i in range(30)
        })).encode()
        self.files = {}
        for i, (tag, cost) in enumerate(zip(paced.ORDER, (100, 75, 99, 90, 80, 103))):
            header = dict(revision="pin", reference=hashlib.sha256(self.reference).hexdigest(),
                          device="metal:test", tensor_ops=True, trial="PacedOnce", profile=False,
                          int8_mlp=tag[0] == "b", reuse_prefix=tag[0] == "c", prefetch_kv=False,
                          unix_ms=50000*i, clock_unix_ns=(50000*i+3)*PER_MS,
                          verify_ms=1, model_ms=1, sessions_ms=1)
            self.files[tag] = [header, *playback(0, tag, cost)]
            save(self.root / f"{tag}.jsonl", self.files[tag])
        self.baseline = self.root / "legacy.jsonl"
        save(self.baseline, [dict(header, trial="Paced"),
                            *(r for turn in range(4) for r in playback(turn, "a1", 120))])

    def test_share_controls_without_mixing_candidates(self):
        report = paced.analyze(self.reference, self.root, self.baseline)
        self.assertTrue(report["checked_d114"])
        self.assertEqual(report["runs"]["c1"]["reused_rows"], 30 * 26)
        self.assertEqual(report["runs"]["b1"]["int8_calls"], 30 * 9 * 87)
        self.assertEqual(report["runs"]["b2"]["final"]["blocked"], 30)
        self.assertEqual(report["runs"]["b1"]["pending_behind_max"], 1)
        int8 = report["candidates"]["int8_mlp"]
        self.assertEqual(int8["partial"]["saved_ms"], [25, 23])
        self.assertEqual(int8["final"]["saved_ms"], [50, 46])
        self.assertTrue(int8["partial"]["passed"])
        self.assertEqual(int8["partial_service"]["later"]["wins"], [30, 30])
        self.assertFalse(report["candidates"]["reuse_prefix"]["partial"]["passed"])

    def test_time_and_late_checks_use_both_unrounded_directions(self):
        logs = {tag: dict(partial=dict(p95_ns=n, late=0))
                for tag, n in zip(("a1", "b1", "b2", "a2"), (101, 99, 98, 99))}
        self.assertFalse(paced.comparison(logs, "b", "partial")["passed"])
        logs["b1"]["partial"]["p95_ns"] = 98
        logs["b2"]["partial"]["p95_ns"] = 96
        self.assertTrue(paced.comparison(logs, "b", "partial")["passed"])
        logs["b2"]["partial"]["late"] = 1
        self.assertFalse(paced.comparison(logs, "b", "partial")["passed"])

    def test_short_tail_counts_only_unfinished_work(self):
        rows = self.files["a1"][1:]
        card = json.loads(self.reference)
        header = self.files["a1"][0]
        paced.bp.check_run(header, rows, card, {})
        rows[0]["name"] = "mixed-03"
        tail = paced.describe(header, rows)["mixed_03"]
        self.assertEqual((tail["gap_ms"], tail["busy_ms"], tail["delivery_ms"]), (0, 100, 200))

    def test_agreement_between_six_logs_cannot_hide_baseline_drift(self):
        for tag, data in self.files.items():
            data[1]["events"][0]["partial"] = "c"*64
            save(self.root / f"{tag}.jsonl", data)
        with self.assertRaisesRegex(ValueError, "D114 output"):
            paced.analyze(self.reference, self.root, self.baseline)

    def test_header_and_process_order(self):
        for field, value in (("int8_mlp", True), ("reuse_prefix", False), ("tensor_ops", False),
                             ("trial", "Paced"), ("prefetch_kv", True), ("profile", True),
                             ("device", "metal:other"), ("unix_ms", 1), ("reference", "changed")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                header, *rows = self.files["c2"]
                save(self.root / "c2.jsonl", [dict(header, **{field: value}), *rows])
                paced.analyze(self.reference, self.root)

    def test_fail_on_a_changed_interim_even_when_the_final_matches(self):
        for field, value in (("partial", "0"*64), ("committed", "1"*64), ("steps", 3),
                             ("prefetch_calls", 22), ("reused_rows", 26), ("int8_mlp_calls", 0)):
            log = self.files["b2"]
            event = log[1]["events"][1]
            old = event[field]
            event[field] = value
            save(self.root / "b2.jsonl", log)
            with self.subTest(field=field), self.assertRaises(ValueError):
                paced.analyze(self.reference, self.root)
            event[field] = old
