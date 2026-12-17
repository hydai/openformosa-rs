"""Check benchmark pairing and comparison rules without downloading weights."""

import io
import json
import unittest
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from itertools import pairwise
from unittest.mock import patch

from reference import check_v1_routes as v1_routes
from reference import check_v2_routes as routes
from reference import compare_demos as demo
from reference import flash_profile as flash
from reference import stage_profile as stages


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


class StageProfileTests(unittest.TestCase):
    def test_scalar_attention_is_only_for_cpu_ocr(self):
        with self.assertRaises(ValueError):
            stages.profile("v1-capped", 1, 2, False, scalar_exp=True)
        with self.assertRaises(ValueError):
            stages.profile("sikadeer", 1, 2, True, scalar_exp=True)

    def test_v1_charges_all_patches_and_excludes_gaps(self):
        p = stages.Observer(lambda: None)
        p.points = dict(flow=list(range(0, 54, 3)), denoised=list(range(2, 56, 3)),
                        vae=[56], decoded=[66])
        times = p.report("v1-capped", 0, 70)
        self.assertEqual(times, dict(flow_ms=36 / 1e6, vae_ms=10 / 1e6))
        p.points["flow"].pop()
        with self.assertRaises(ValueError):
            p.report("v1-capped", 0, 70)

    def test_v2_counts_voice_once_and_uses_final_plan(self):
        p = stages.Observer(lambda: None)
        p.points = dict(voice=[1], sampled=[3], prepared=[4, 6], decode=[10], seal=[13])
        profile = p.report("v2-fixed", 0, 15)
        sample = dict(ms=15 / 1e6, profile=profile)
        totals = stages.split("v2-fixed", sample)
        self.assertEqual(totals["plan"], 6 / 1e6)
        self.assertEqual(totals["flow"], 4 / 1e6)
        self.assertAlmostEqual(totals["remaining"], 0)
        self.assertNotIn("voice", totals)
        p.reset()
        with self.assertRaises(ValueError):
            p.report("v2-fixed", 0, 15)

    def test_ocr_requires_equal_prompt_and_decode_work(self):
        expected = ["abc", 18, "eos"]
        profile = dict(vision_ms=6, prefill_ms=2, decode_ms=1, prefix_tokens=509)
        row = dict(result=expected, ms=10, profile=profile)
        pair = dict(torch=row, rust=row)
        self.assertEqual(stages.check("sikadeer", pair, expected)["rust"]["remaining"], 1)
        shifted = row | dict(profile=profile | dict(prefix_tokens=508))
        with self.assertRaises(ValueError):
            stages.check("sikadeer", dict(torch=shifted, rust=shifted), expected)
        for update in [dict(result=["abc", 18, "cap"]), dict(profile=profile | dict(prefix_tokens=508))]:
            with self.assertRaises(ValueError):
                stages.check("sikadeer", pair | dict(rust=row | update), expected)

    def test_invalid_durations_and_acoustic_lengths(self):
        for t in [-1, float("nan"), float("inf"), 20]:
            with self.assertRaises(ValueError):
                stages.split("v1-capped", dict(ms=10, profile=dict(flow_ms=1, vae_ms=t)))
        for name, bad in [("v1-capped", [138240, 17]), ("v2-fixed", [42880, [133]])]:
            record = dict(result=bad)
            with self.assertRaises(ValueError):
                stages.check(name, dict(torch=record, rust=record), bad)

    def test_profile_checks_the_actual_tensor_route(self):
        work = [138240, 18]
        row = dict(result=work, ms=5,
                   profile=dict(flow_ms=3, vae_ms=1, flow=dict(tensor_dispatches=0)))
        pair = dict(torch=row, rust=row)
        stages.check("v1-capped", pair, work)
        with self.assertRaises(ValueError):
            stages.check("v1-capped", pair, work, tensor=True)
        row["profile"]["flow"]["tensor_dispatches"] = 13608
        stages.check("v1-capped", pair, work, tensor=True)

    def test_auto_requires_only_gpu_speech_without_explicit_tiles(self):
        for model, backend, tiled in [("sikadeer", "gpu", False), ("v1", "cpu", False),
                                      ("v2-fixed", "gpu", True)]:
            with self.assertRaises(ValueError):
                demo.bench(model, backend, 2, 2, tiled=tiled, auto=True)

    def test_mps_rng_only_compares_automatic_natural_speech(self):
        for model, backend, auto in [("v1", "cpu", True), ("v2", "gpu", False),
                                     ("v1-capped", "gpu", True), ("v2-fixed", "gpu", True)]:
            with self.assertRaises(ValueError):
                demo.bench(model, backend, 2, 2, auto=auto, mps_rng=True)

        for model in ("v1", "v2"):
            commands = []

            @contextmanager
            def fake(cmd):
                commands.append(cmd)
                yield lambda: dict(ms=1, result=41280 if cmd[0] == demo.RUST else 41600)

            output = io.StringIO()
            with patch.object(demo, "resident", fake), redirect_stdout(output):
                demo.bench(model, "gpu", 2, 2, auto=True, mps_rng=True)
            self.assertEqual(commands, [[*demo.upstream(model, "mps"), "tts-auto-mps"],
                                        [demo.RUST, model, "metal", "tts-auto-mps"]])
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertTrue(all(row["variant"] == "tts-auto-mps" for row in rows))
            self.assertIsNone(rows[-1]["summary"]["ratio"])

    def test_gpu_variants_are_labeled_on_every_request_and_summary(self):
        with self.assertRaises(ValueError):
            demo.bench("v1-capped", "gpu", 2, 2, tiled=True)
        with self.assertRaises(ValueError):
            demo.bench("v2-fixed", "cpu", 2, 2, tiled=True)
        commands = []

        @contextmanager
        def fake(cmd):
            commands.append(cmd)
            yield lambda: dict(ms=1, result=[42880, [134]])

        for tag, flags in [("tensor-16x32-overlap", {"tiled": True}), ("tts-auto", {"auto": True})]:
            with self.subTest(tag=tag):
                commands.clear()
                output = io.StringIO()
                with patch.object(demo, "resident", fake), redirect_stdout(output):
                    demo.bench("v2-fixed", "gpu", 2, 2, **flags)
                self.assertEqual(commands, [demo.upstream("v2-fixed", "mps"),
                                            [demo.RUST, "v2-fixed", "metal", tag]])
                rows = [json.loads(s) for s in output.getvalue().splitlines()]
                self.assertEqual(len(rows), 5)
                self.assertTrue(all(r["variant"] == tag for r in rows))


class V2RouteTests(unittest.TestCase):
    def test_balanced_positions(self):
        for names, count in [(["metal", "fast"], 2), (["metal", "tensor", "fast"], 6)]:
            for j in range(9):
                orders = [routes.order(names, i, j) for i in range(count)]
                for column in zip(*orders):
                    self.assertEqual(Counter(column), Counter(names * (count // len(names))))

    def test_same_duration_cannot_hide_a_wrong_route_or_waveform(self):
        case = dict(name="tiny", frames=[1], short_tiles=576,
                    wav=routes.hashlib.sha256(b"audio").hexdigest())
        timing = dict(voice_overlap=True, flow_frames=[1], flow_tensor_dispatches=592,
                      flow_small_dispatches=576, synthesis_ms=3.)
        record = dict(ok=True, watermark="AudioSeal", sample_rate=16000, pad=0, overflow=0,
                      seed=17, steps=8, cfg=2.5, device="tensor", voice_backend="cpu",
                      wav={"sha256": case["wav"]}, timing=timing)
        with patch.object(routes.Path, "read_bytes", return_value=b"audio") as read:
            path = routes.Path("test.wav")
            self.assertEqual(routes.check(case, "fast", record, path), 3.)
            for override in [dict(voice_overlap=False), dict(flow_small_dispatches=0)]:
                with self.assertRaises(ValueError):
                    routes.check(case, "fast", record | dict(timing=timing | override), path)
            read.return_value = b"other"
            with self.assertRaises(ValueError):
                routes.check(case, "fast", record, path)


class V1RouteTests(unittest.TestCase):
    def test_same_sample_count_does_not_mask_truncation_or_generic_dispatch(self):
        case = v1_routes.CASES[0]
        count = 18 * 9 * 12 * 7
        chunk = dict(patches=18, reason="stop_hysteresis", flow_small_dispatches=count,
                     flow=dict(tensor_dispatches=count), stop_probabilities=[], pause_samples=0)
        result = dict(capped=False, steps=10, seed=314159, cfg=2, sample_rate=48000, clipped=0,
                      tensor_ops=True, fallback=None, samples=138240, peak=0.9,
                      wav_sha256=v1_routes.hashlib.sha256(b"audio").hexdigest(), chunks=[chunk])
        with patch.object(v1_routes.Path, "read_bytes", return_value=b"audio"):
            path = v1_routes.Path("test.wav")
            v1_routes.check(result, path, case, True)
            for change in [dict(reason="max_len"), dict(flow_small_dispatches=0)]:
                with self.assertRaises(ValueError):
                    v1_routes.check(result | dict(chunks=[chunk | change]), path, case, True)
