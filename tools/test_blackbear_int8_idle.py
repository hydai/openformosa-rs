"""D125 paired timing, trial ordering and replay integrity, without real recordings."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reference import blackbear_int8_idle as idle
from test_blackbear_head_windows import sample as command_packet


def frame(steps, index, due, previous):
    event, ref = command_packet(steps, index, due, max(due, previous))
    event["profile"]["calls"][0]["rows"] = ref["prefill"]["rows"] = (32, 40)[index]
    event["submit_ms"] = [event["start_ns"]/idle.PER_MS + 10 + 3*i for i in range(steps)]
    return event, ref


def trial(steps, gap=(0, 640), name="mixed-00"):
    warm, prime_ref = frame(2, 0, 0, 0)
    first, a = frame(steps, 0, warm["end_ns"] + gap[0]*idle.PER_MS, warm["end_ns"])
    second, b = frame(3, 1, first["start_ns"] + gap[1]*idle.PER_MS, first["end_ns"])
    row = dict(name=name, gap=gap, prime=warm, first=first, second=second)
    return row, {idle.PRIME: [prime_ref], name: [a, b, {}, {"final": True}]}


class IdleTests(unittest.TestCase):
    def test_previous_token_is_prime_or_last_step_of_first_packet(self):
        for steps, idle_ms in ((1, 738.5), (2, 638.5), (3, 635.5)):
            got = idle.sample(*trial(steps))
            self.assertEqual((got["idle"], got["until_gpu"]), (idle_ms, idle_ms+.5))
            self.assertEqual((got["lead"], got["spacing"], got["packet_gap"]), (0, 640, 540))
            self.assertEqual(got["combined_service"], 200)
            self.assertEqual(got["first_token_before_gpu"], None if steps == 1 else .5)
        got = idle.sample(*trial(2, (1280, 0)))
        self.assertEqual((got["lead"], got["spacing"], got["packet_gap"]), (1280, 100, 0))

    def test_clock_must_be_relative_ordered_and_inside_the_packet(self):
        for stamps in ([10], [0, 13], [4, 13], [10, 12], [10, 99], [10, float("nan")]):
            row, ref = trial(1)
            row["prime"]["submit_ms"] = stamps
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                idle.sample(row, ref)
        row, ref = trial(1)
        row["second"]["windows"][1]["commit_uptime_s"] = 99
        with self.assertRaisesRegex(ValueError, "relative"):
            idle.sample(row, ref)

    def test_all_three_packets_are_checked(self):
        for label in ("prime", "first", "second"):
            for key in ("due_ns", "int8_calls", "ids"):
                row, ref = trial(3)
                event = row[label]
                if key == "ids":
                    event["signature"][key] = "changed"
                else:
                    event[key] += 1
                with self.subTest(packet=label, key=key), self.assertRaises(ValueError):
                    idle.sample(row, ref)

    def test_absent_driver_timing_is_not_zero(self):
        row, ref = trial(1)
        windows = row["second"]["windows"]
        windows[1] = dict(windows[1], scheduling={"status": "unavailable"})
        row["first"]["windows"][0]["scheduling"] = {"status": "invalid"}
        got = idle.sample(row, ref)
        self.assertIsNone(got["scheduling"])
        self.assertIsNone(got["first_prefill_scheduling"])
        self.assertEqual(got["prefill_scheduling"], .25)
        self.assertEqual(got["before_gpu"], .5)

    def test_each_order_must_clear_its_own_drift(self):
        a, b = idle.PAIRS["lead"]
        passes = [{("x", a): dict(t=x), ("x", b): dict(t=y)}
                  for x, y in ((1, 6), (2, 5), (1, 5), (1, 5))]
        comparison = idle.compare(passes, ["x"], a, b, "t")
        self.assertEqual((comparison["status"], comparison["increases"],
                          comparison["median_paired_ms"]), ("higher", 4, 4))
        for value, expected in ((3, "inconclusive"), (None, "missing")):
            passes[3]["x", a]["t"] = value
            self.assertEqual(idle.compare(passes, ["x"], a, b, "t")["status"], expected)

    def test_complete_grid_rejects_swaps_and_missing_passes(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        names = [f"mixed-{i:02}" for i in range(8)]
        steps = dict(zip(names, [1, 1, 2, 3, 2, 1, 1, 3], strict=True))
        positions = [[n, i] for n in names for i in range(2 + (n == names[0]))]
        card = dict(source="fixture", revision="local", cases=names + [str(i) for i in range(22)])
        header = dict(device="metal:fixture", tensor_ops=True, revision=card["revision"])
        baseline = root / "baseline"
        with baseline.open("w") as f:
            print(json.dumps(dict(header, reuse_prefix=False)), file=f)
            for n in card["cases"]:
                _, ref = trial(steps.get(n, 1), name=n)
                print(json.dumps(dict(name=n, events=ref[n], ok=True)), file=f)
        meta = dict(header, source=card["source"], positions=positions, prime=idle.PRIME,
                    gaps=idle.GAPS, baseline=hashlib.sha256(baseline.read_bytes()).hexdigest(),
                    int8_mlp=True, packed_bytes=0, model_ms=1, verify_ms=2, session_ms=3)
        paths = [root / "clip", root / "gap"]
        for p in paths:
            jobs = idle.schedule(names, p.name)
            with p.open("w") as f:
                print(json.dumps(dict(meta, order=p.name)), file=f)
                for turn, layout in enumerate((jobs, jobs[::-1])):
                    for slot, (name, gap) in enumerate(layout):
                        row, _ = trial(steps[name], gap, name)
                        print(json.dumps(dict(row, turn=turn, slot=slot)), file=f)
        groups = idle.analyze(card, positions, baseline, paths)["groups"]
        for group in groups.values():
            self.assertEqual([cell["scheduling_count"] for cell in group["cells"]], [16]*9)
            self.assertEqual(group["comparisons"]["lead"]["before_gpu"]["ties"], 16)
        with self.assertRaisesRegex(ValueError, "order"):
            idle.analyze(card, positions, baseline, paths[::-1])
        lines = paths[1].read_bytes().splitlines(keepends=True)
        lines[-1], lines[-2] = lines[-2], lines[-1]
        for changed, error in ((lines, "layout"), (lines[:-1], "incomplete")):
            paths[1].write_bytes(b"".join(changed))
            with self.assertRaisesRegex(ValueError, error):
                idle.analyze(card, positions, baseline, paths)
