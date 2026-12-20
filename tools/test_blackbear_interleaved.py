"""Synthetic clock, dispatch and aggregation tests for D132."""
import copy
import unittest

from reference import blackbear_interleaved as replay
from test_blackbear_head_windows import sample


def make_run(steps, due, variant):
    run, expected = sample(steps, 0, due, due)
    run["signature"] = {k: expected[k] for k in replay.FIELDS}
    run["profile"]["encoder_ms"] = 0
    run.update(variant=variant, token_dispatches=469*(steps-1), fused_mlp_calls=0,
               attention_calls=88*(steps-1)*(variant in ("B", "H")),
               prefetch_calls=22*(steps-1)*(variant in ("B", "P")))
    return run, expected


def fixture():
    reference = {"mixed-02": [None]*10, "mixed-00": [None]*15, "zh-01": [None]*3}
    positions = [("zh-01", i) for i in range(3)]
    rows = []
    due = 0
    for index, ((name, i), steps) in enumerate(zip(replay.PILOT+positions, (17, 15, 1, 3, 9), strict=True)):
        runs = []
        for variant in ("AAABBABAAB" if index % 2 == 0 else "AABAABABBA"):
            due += replay.bp.STEP_NS
            run, reference[name][i] = make_run(steps, due, variant)
            runs.append(run)
        rows.append(dict(name=name, index=i, pilot=index < 2, runs=runs))
    return rows, reference, positions


class InterleavedTests(unittest.TestCase):
    def test_fixed_spacing_empty_slots_and_independent_switches(self):
        _, reference, _ = fixture()
        rows = []
        due = 0
        jobs = [(gap, n, i, v) for gap in (1, 2) for n, i in replay.PILOT for v in "-AHPB"]
        for turn, sweep in enumerate((jobs, jobs[::-1])):
            for gap, name, i, fill in sweep:
                runs = []
                for variant in "B"+fill*gap+"B":
                    due += replay.bp.STEP_NS
                    if variant != "-":
                        runs.append(make_run(reference[name][i]["steps"], due, variant)[0])
                start = .5 + .05*turn + (.25 if fill == "P" else 0)
                windows = runs[-1]["windows"]
                windows[1] = dict(windows[1], gpu_start_ms=start, gpu_end_ms=start+1)
                rows.append({"pass": turn, "name": name, "index": i, "gap": gap, "fill": fill, "runs": runs})
        report = replay.compare_gaps(rows, reference)
        self.assertEqual(len(report), 20)
        for item in report:
            self.assertEqual(item["increased"], item["fill"] == "P")
            self.assertAlmostEqual(item["repeat_delta_ms"], .05)
            for target in item["targets"]:
                self.assertEqual(target["spacing_ms"], (item["gap"]+1)*640)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            replay.compare_gaps(rows[:-1], reference)
        rows[2]["runs"][1]["prefetch_calls"] = 16*22
        with self.assertRaisesRegex(ValueError, "dispatches"):
            replay.compare_gaps(rows, reference)
        rows[0]["runs"][-1]["due_ns"] -= replay.bp.STEP_NS
        with self.assertRaisesRegex(ValueError, "clock"):
            replay.compare_gaps(rows, reference)

    def test_split_commands_without_adding_commit_or_scheduling(self):
        run, expected = make_run(3, 100, "B")
        t = replay.measure(run, expected, "B", 100, 0)
        self.assertEqual((t["decode"], t["gpu"], t["prefill_gpu"], t["token_gpu"]), (9, 3, 1, 2))
        self.assertEqual((t["before_gpu"], t["after_gpu"], t["wait_minus_gpu"]), (1.5, 1.5, 3))
        self.assertEqual(t["other"] + sum(t[k] for k in replay.PARTS), t["decode"])
        self.assertEqual(t["other"], 1.5)

    def test_no_pilot_leakage_and_weighting_by_token_count(self):
        pilot, full, missed = replay.verify(*fixture())
        self.assertEqual([p["steps"] for p in pilot], [17, 15])
        self.assertEqual(missed, 0)
        # Give the two tokens of the short input a different cost. The
        # eight long tokens should carry four times as much weight.
        full[1]["slots"]["AA"][0]["token_gpu"] = 6
        report = replay.summarize(pilot, full, missed)
        total = report["total"]
        self.assertEqual((total["count"], total["tokens"]), (3, 10))
        self.assertEqual(total["mean_ms"]["AA"][0]["gpu_per_token"], 1.4)
        self.assertIsNone(report["groups"]["one"]["mean_ms"]["AA"][0]["gpu_per_token"])
        self.assertEqual(total["mean_ms"]["ABBA"][0]["decode"], 13)
        self.assertEqual(total["mean_ms"]["BAAB"][0]["decode_p95"], 27)
        self.assertFalse(report["passed"])

    def test_fixed_clock_order_and_replay_identity(self):
        rows, reference, keys = fixture()
        for row, change in ((0, dict(pilot=False)), (2, dict(index=1)), (4, dict(runs=[]))):
            bad = copy.deepcopy(rows)
            bad[row].update(change)
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "wrong partial"):
                replay.verify(bad, reference, keys)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            replay.verify(rows[:-1], reference, keys)
        for change in (dict(variant="A"), dict(due_ns=1), dict(start_ns=0)):
            bad = copy.deepcopy(rows)
            # The second pilot runs BAAB before ABBA.
            bad[1]["runs"][2].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "clock"):
                replay.verify(bad, reference, keys)

    def test_first_token_gaps_are_local_to_an_input_and_skip_prefill_only(self):
        rows, _, _ = fixture()
        full = rows[2:]
        # ABBA first: B at 3,4,6,9. BAAB first: B at 2,5,7,8.
        for row, slots in zip(full[1:], ((8, 7, 5), (4, 6, 9)), strict=True):
            for gap, slot in enumerate(slots):
                first = row["runs"][slot]["windows"][1]
                first["gpu_start_ms"] = .5+gap
        full[1]["runs"][5]["windows"][1]["scheduling"] = dict(status="unavailable")
        result = replay.first_tokens(full)
        self.assertEqual([r["count"] for r in result["A"]], [5, 3, 2])
        self.assertEqual([r["count"] for r in result["B"]], [2, 2, 2])
        self.assertEqual([r["median_ms"] for r in result["B"]], [.5, 1.5, 2.5])
        self.assertEqual(result["B"][2]["measured"], 1)
        self.assertIsNone(result["B"][2]["scheduling_median_ms"])
        self.assertEqual([r["median_ms"] for r in result["b_minus_consecutive"]], [1, 2])
        self.assertEqual([r["increases"] for r in result["b_minus_consecutive"]], [2, 2])

    def test_reject_a_changed_input_or_step_even_if_both_arms_agree(self):
        run, base = make_run(3, 100, "B")
        for key in replay.FIELDS:
            bad = dict(run, signature=dict(run["signature"], **{key: "changed"}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "changed input"):
                replay.measure(bad, base, "B", 100, 0)
        for key in ("prefetch_calls", "attention_calls", "token_dispatches", "int8_calls",
                    "head_calls", "fused_mlp_calls"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "dispatches"):
                replay.measure(dict(run, **{key: 1}), base, "B", 100, 0)
        run["windows"][2]["gpu_end_ms"] = 0
        with self.assertRaisesRegex(ValueError, "window"):
            replay.measure(run, base, "B", 100, 0)

    def test_both_pair_directions_must_beat_both_control_gaps(self):
        self.assertTrue(replay.gate([10, 11], "ABBA", [10, 8, 7, 10])["passed"])
        self.assertEqual(replay.gate([10, 11], "BAAB", [8, 10, 10, 7])["saved_ms"], [2, 3])
        self.assertFalse(replay.gate([10, 12], "ABBA", [10, 8, 7, 10])["passed"])
        self.assertFalse(replay.gate([10, 10], "BAAB", [8, 10, 12, 8])["passed"])
        self.assertFalse(replay.gate([10, 10], "ABBA", [10, 4, 11, 10])["passed"])

    def test_missed_interval_or_one_failed_gate_blocks_the_result(self):
        rows, reference, keys = fixture()
        rows[-1]["runs"][-1]["end_ns"] += replay.bp.STEP_NS
        pilot, full, missed = replay.verify(rows, reference, keys)
        self.assertEqual(missed, 1)
        for e in full:
            for block in replay.ORDERS:
                for v, ms in zip(block, e["slots"][block], strict=True):
                    if v == "B" and e["steps"] > 1:
                        ms["decode"] -= 1
                        ms["token_gpu"] -= 1
        self.assertTrue(replay.summarize(pilot, full, 0)["passed"])
        self.assertFalse(replay.summarize(pilot, full, missed)["passed"])
        full[-1]["slots"]["BAAB"][-1]["decode"] += 3
        self.assertFalse(replay.summarize(pilot, full, 0)["passed"])
