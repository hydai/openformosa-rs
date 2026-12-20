"""D127 checks with synthetic timings only."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from reference import blackbear_host_encode as he
from test_blackbear_head_windows import sample


def event(steps, variant, detailed, index=0, due=100, previous=0, final=False):
    start = max(due, previous)
    row, base = sample(steps, index, due, start, final=final)
    row["end_ns"] = start + 150_000_000
    row["attention_calls"] = 88 * (steps-1) * (variant == "B")
    row["encode_marks_ms"] = [[(i+1) / 100 for i in range(32)]] * (steps * detailed)
    if not detailed:
        row["windows"] = []
    return row, base


def recordings(variant, detailed, reverse):
    clips, base = [], {}
    for name, (samples, count, partial, final) in he.CLIPS.items():
        n = samples * he.bp.SAMPLE_NS // he.bp.STEP_NS - 1
        steps, extra = divmod(count - partial - final, n)
        events, reference, previous = [], [], 0
        for i, size in enumerate([steps+1]*extra + [steps]*(n-extra) + [partial, final]):
            due = min((i + 1) * he.bp.STEP_NS, samples * he.bp.SAMPLE_NS)
            row, expected = event(size, variant, detailed, i, due, previous, i == n+1)
            events.append(row)
            reference.append(expected)
            previous = row["end_ns"]
        clips.append(dict(name=name, events=events))
        base[name] = reference
    return clips[::-1] if reverse else clips, base


class EncodingTests(unittest.TestCase):
    def test_windows_do_not_double_count_and_layer_groups_partition_encode(self):
        for detailed in (False, True):
            row, base = event(3, "B", detailed)
            ms = he.measure(row, base, 0, 100, 0, "B", detailed)
            self.assertEqual((ms["encode"], ms["gpu"], ms["wait_minus_gpu"]), (1.5, 3., 3.))
            self.assertEqual((ms["prefill_encode"], ms["token_encode"]), (.5, 1.))
            self.assertEqual(ms["service_remainder"], 142.5)
            self.assertEqual("before_gpu" in ms, detailed)
            self.assertEqual("setup" in ms, detailed)
        self.assertAlmostEqual(ms["before_gpu"] + ms["after_gpu"], 3.)
        self.assertAlmostEqual(ms["attention_layers"], .66)
        self.assertAlmostEqual(ms["mamba_layers"], .21)
        self.assertAlmostEqual(ms["layer_28"], .03)
        self.assertAlmostEqual(ms["setup"] + ms["input"] + ms["output"] + ms["close"], .63)

    def test_reject_incomplete_unordered_and_nonfinite_boundaries(self):
        marks = list(range(32))
        for broken in (marks[:-1], marks + [32], [-1]+marks[1:], marks[::-1],
                       marks[:-1] + [math.nan], marks[:-1] + [math.inf], marks[:-1]+[33]):
            with self.subTest(marks=broken), self.assertRaisesRegex(ValueError, "boundary"):
                he.split_encode(broken, 32)

    def test_projections_and_probes_cannot_leak_into_controls(self):
        traced, base = event(2, "B", True)
        plain, _ = event(2, "C", False)
        for variant, detailed, row in (
            ("C", True, traced), ("B", False, plain), ("A", False, dict(plain, head_calls=1)),
            ("C", False, dict(plain, encode_marks_ms=traced["encode_marks_ms"])),
            ("A", False, dict(plain, windows=traced["windows"])),
            ("B", True, dict(traced, encode_marks_ms=[])),
        ):
            with self.subTest(variant=variant, detailed=detailed), self.assertRaises(ValueError):
                he.measure(row, base, 0, 100, 0, variant, detailed)
        plain["profile"]["calls"][1]["wait_ms"] = .5
        plain["decoder"]["wait_ms"] = 2.5
        with self.assertRaisesRegex(ValueError, "timing"):
            he.measure(plain, base, 0, 100, 0, "A", False)

    def test_pair_same_occurrence_when_probe_order_flips(self):
        def trial(reverse):
            passes = []
            for slot, variant in enumerate("".join(he.hw.ORDERS[reverse])):
                # The second visit to each variant is 1 ms slower.
                first = (slot >= 3) ^ reverse
                for detailed in (first, not first):
                    encode = 8 + (slot >= 3) - 2*(variant == "B") + 3*detailed
                    passes.append(dict(variant=variant, detailed=detailed, ms={"final": dict(encode=encode)}))
            return dict(passes=passes)

        trials = [trial(False), trial(True)]
        projection = he.compare(trials, ("C", False), ("B", False))["final"]["encode"]
        self.assertEqual(projection["candidate_minus_control_ms"], [[-2, -2], [-2, -2]])
        self.assertEqual(projection["status"], "lower")
        cost = he.compare(trials, ("B", False), ("B", True))["final"]["encode"]
        self.assertEqual(cost["candidate_minus_control_ms"], [[3, 3], [3, 3]])
        self.assertEqual(cost["status"], "higher")
        # One difference now equals its control drift. Reject even if all signs agree.
        control = trials[1]["passes"][-2]
        self.assertEqual((control["variant"], control["detailed"]), ("B", False))
        control["ms"]["final"]["encode"] += 1
        cost = he.compare(trials, ("B", False), ("B", True))["final"]["encode"]
        self.assertEqual(cost["repeat_ms"], [1, 2])
        self.assertEqual(cost["candidate_minus_control_ms"], [[3, 3], [3, 2]])
        self.assertEqual(cost["status"], "inconclusive")

    def test_two_orders_hold_the_same_model_and_replay_the_full_history(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        card = dict(revision="r", source="s", cases={name: dict(samples=spec[0], language="zh")
                                                     for name, spec in he.CLIPS.items()})
        _, base = recordings("A", False, False)
        base.update({str(i): [] for i in range(28)})
        card["cases"].update({str(i): {} for i in range(28)})
        baseline = root / "baseline"
        header = dict(revision="r", device="metal:test", tensor_ops=True, reuse_prefix=False)
        baseline.write_text(json.dumps(header) + "\n" + "".join(
            json.dumps(dict(name=k, events=v, ok=True)) + "\n" for k, v in base.items()))
        meta, _ = he.hw.control(card, baseline)
        paths = [root / "first", root / "second"]
        for reverse, order, path in zip((False, True), he.hw.ORDERS, paths, strict=True):
            rows = [dict(meta, order=order, half_head=False)]
            for load, block in enumerate(order):
                for variant in block:
                    slot = (len(rows)-1)//2
                    first = (slot >= 3) ^ reverse
                    for detailed in (first, not first):
                        clips, _ = recordings(variant, detailed, reverse)
                        rows.append(dict(variant=variant, load=load, slot=slot, detailed=detailed,
                                         packed_bytes=he.PACKED*(variant != "A"), verify_ms=1.,
                                         model_ms=10.+load, session_ms=1., clips=clips))
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = he.analyze(card, baseline, paths)
        group = "mixed-04/final"
        self.assertEqual(report["plain"]["combined"][group]["encode"]["status"], "inconclusive")
        self.assertEqual(report["probe"]["C"][group]["encode"]["repeat_ms"], [0., 0.])
        self.assertEqual(report["trials"][1]["passes"][0]["ms"][group]["busy"], 149.)
        self.assertIn("layer_0", report["detailed"]["projection"][group])
        self.assertNotIn("layer_0", report["plain"]["projection"][group])
        for changes in (dict(detailed=False), dict(packed_bytes=0), dict(load=1),
                        dict(model_ms=99.), dict(clips=rows[1]["clips"][::-1])):
            old = rows[1]
            rows[1] = dict(old, **changes)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaises(ValueError):
                he.trial(path, True, meta, card, base)
            rows[1] = old
        rows[1]["clips"][0]["events"][0]["signature"]["ids"] = "changed"
        with self.assertRaisesRegex(ValueError, "changed"):
            he.run(rows[1], True, card, base)
