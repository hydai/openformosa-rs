"""D124 timing and replay checks with synthetic inputs only."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reference import blackbear_head_windows as hw


def sample(steps, index, due, start, half=False, final=False):
    sig = dict(input="a", first="b", ids="c", committed="d", partial="e", steps=steps,
               rows=8, final=final, decoder_tensor=210, encoder_tensor=45, reused=0)
    # Commit overlaps the first 0.25 ms of GPU execution.
    call = dict(rows=1, wall_ms=3., gpu_ms=1., wait_ms=2., encode_ms=.5)
    calls = [dict(call, rows=32)] + [call] * (steps - 1)
    window = dict(submit_end_ms=.75, gpu_start_ms=.5, gpu_end_ms=1.5, returned_ms=2.,
                  scheduling=dict(status="measured", start_ms=.25, end_ms=.75))
    event = dict(index=index, due_ns=due, start_ns=start, end_ns=start+100_000_000,
                 head_calls=(steps-1)*half, int8_calls=(steps-1)*87, signature=sig,
                 decoder=dict(tensor_dispatches=210, split_attention_calls=0,
                              gpu_ms=steps, wait_ms=steps*2, encode_ms=steps*.5),
                 profile=dict(calls=calls, decoder_ms=steps*3, first_id_ms=3., encoder_ms=5.),
                 windows=[window]*steps)
    return event, dict(sig, prefill=dict(rows=32))


class WindowTests(unittest.TestCase):
    def test_commit_is_separate_and_previous_service_is_blocking(self):
        event, base = sample(2, 1, 1_000_000, 3_000_000, half=True)
        got = hw.measure(event, base, 1, 1_000_000, 2_500_000, "B")
        self.assertEqual((got["busy"], got["service"], got["delivery"]), (1.5, 100, 102))
        self.assertEqual(got["wake"], .5)
        parts = got["commands"][1]
        self.assertEqual((parts["commit"], parts["commit_overlap"]), (.75, .25))
        self.assertEqual(sum(parts[k] for k in ("encode", "before_gpu", "gpu", "after_gpu", "other")), 3.)
        self.assertEqual(parts["host_command"], 1.5)

    def test_only_intersect_scheduling_with_time_before_gpu(self):
        event, _ = sample(1, 0, 100, 100)
        w = event["windows"][0]
        for status in ("unavailable", "invalid"):
            result = hw.scheduling(dict(w, scheduling=dict(status=status)))
            self.assertEqual(result["unclassified"], .5)
            self.assertEqual(sum(result.values()), .5)
        for end, during, after in ((.375, .125, .125), (.75, .25, 0.)):
            w["scheduling"]["end_ms"] = end
            result = hw.scheduling(w)
            self.assertEqual((result["scheduling"], result["after_schedule"]), (during, after))
            self.assertEqual(sum(result.values()), .5)
        w["scheduling"]["end_ms"] = .1
        with self.assertRaisesRegex(ValueError, "scheduling"):
            hw.scheduling(w)

    def test_reject_work_drift_missing_windows_or_changed_clock(self):
        event, base = sample(2, 0, 100, 100)
        for key, value in (("head_calls", 1), ("int8_calls", 0), ("due_ns", 101),
                           ("windows", []), ("signature", dict(event["signature"], ids="changed"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                hw.measure(dict(event, **{key: value}), base, 0, 100, 0, "C")
        with self.assertRaisesRegex(ValueError, "dispatches"):
            hw.measure(event, base, 0, 100, 0, "B")
        event["windows"][1]["returned_ms"] = 1
        with self.assertRaisesRegex(ValueError, "window"):
            hw.measure(event, base, 0, 100, 0, "A")

    def test_first_token_group_resets_at_clip_boundary_and_skips_prefill(self):
        first, _ = sample(1, 0, 1, 1)
        second, _ = sample(3, 1, 2, 2)
        second["windows"][1] = dict(second["windows"][1], gpu_start_ms=1.,
                                     scheduling=dict(status="unavailable"))
        other, _ = sample(2, 2, 3, 3)
        final, _ = sample(2, 3, 4, 4, final=True)
        rows = [dict(clips=[dict(events=[first, second, other, first]), dict(events=[other, final])])]
        groups = hw.first_tokens(rows)
        self.assertEqual([group["calls"] for group in groups.values()], [1, 1, 1])
        self.assertEqual(groups["after_prefill_only"]["median_ms"], 1.)
        self.assertIsNone(groups["after_prefill_only"]["median_scheduling_ms"])
        self.assertEqual(groups["clip_start"]["median_scheduling_ms"], .25)

    def test_both_directions_and_both_load_orders_must_clear_control_drift(self):
        lower = ([9, 10], [7, 8])
        higher = ([9, 10], [12, 13])
        with self.assertRaisesRegex(ValueError, "incomplete comparison"):
            hw.contrast([lower])
        for pair, expected in ((lower, "lower"), (higher, "higher")):
            self.assertEqual(hw.contrast([pair, pair])["status"], expected)
        for other in (higher, ([9, 10], [8, 7]), ([9, 10], [7, 11])):
            self.assertEqual(hw.contrast([lower, other])["status"], "inconclusive")

    def test_full_pair_keeps_shared_loads_and_rejects_swapped_controls(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        baseline = root / "control"
        card = dict(revision="r", source="s", cases={})
        control = dict(revision="r", device="metal:test", tensor_ops=True, reuse_prefix=False)
        positions, clips, reference = [], [], []
        slow_count = other_count = 0
        # 78 events with 303 single-token steps across 17 selected positions.
        for i, n in enumerate([8, 8, 10, 9, 12, 8, 12, 10]):
            name = f"mixed-0{i}"
            tail = name == hw.TAIL
            targets = [8, 9] if tail else list(range(n - (3 if i == 0 else 2), n))
            positions.extend([name, j] for j in targets)
            card["cases"][name] = dict(samples=n * 10240 + 16)
            observed, expected = [], []
            for j in range(n + 1):
                if j in targets:
                    steps = 18 if slow_count < 3 else 19
                    slow_count += 1
                elif tail and j >= 11:
                    steps = 11 if j == 11 else 30
                elif j < n:
                    steps = 9 if other_count < 48 else 8
                    other_count += 1
                else:
                    steps = 1
                due = min((j+1)*640, n*640+1)*1_000_000
                event, base = sample(steps, j, due, max(due, observed[-1]["end_ns"] if j else 0),
                                     final=j == n)
                observed.append(event)
                expected.append(base)
            clips.append(dict(name=name, events=observed if tail else observed[:-1]))
            reference.append(dict(name=name, events=expected, ok=True))
        for i in range(22):
            name = f"unused-{i}"
            card["cases"][name] = {}
            reference.append(dict(name=name, ok=True, events=[]))
        baseline.write_text("\n".join(map(json.dumps, [control, *reference])))
        header = dict(revision="r", source="s", device="metal:test", positions=positions,
                      tensor_ops=True, int8_mlp=True, baseline=hashlib.sha256(baseline.read_bytes()).hexdigest())
        half = copy.deepcopy(clips)
        for clip in half:
            for event in clip["events"]:
                event["head_calls"] = event["signature"]["steps"]-1
        paths = []
        for i, order in enumerate(hw.ORDERS):
            path = root / str(i)
            paths.append(path)
            rows = [dict(header, order=order)]
            for load, block in enumerate(order):
                for v in block:
                    rows.append(dict(slot=len(rows)-1, load=load, variant=v, verify_ms=1, model_ms=1,
                                     session_ms=1, packed_bytes=hw.PACKED*(v != "A"),
                                     clips=half if v == "B" else clips))
            path.write_text("\n".join(map(json.dumps, rows)))
        result = hw.analyze(card, positions, baseline, paths)
        self.assertEqual(result["trials"][0]["passes"][0]["ms"]["final"]["busy"], 99.)
        self.assertEqual(result["projection"]["token"]["wall"]["status"], "inconclusive")
        with self.assertRaisesRegex(ValueError, "wrong trial"):
            hw.analyze(card, positions, baseline, paths[::-1])
        for field in ("load", "packed_bytes"):
            bad = [rows[0], dict(rows[1], **{field: 1}), *rows[2:]]
            path.write_text("\n".join(map(json.dumps, bad)))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "resident matrix"):
                hw.trial(path, order, header, {}, card, {})
