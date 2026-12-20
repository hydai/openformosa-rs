"""D122 replay validation without Metal, speech or model weights."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from reference import blackbear_int8_stages as stages


def save(path, header, rows):
    path.write_text("\n".join(map(json.dumps, [header, *rows])), encoding="utf-8")


def replay(slot, variant, history, target):
    quant = variant.startswith("Int8")
    sampled = variant.endswith("Counters")
    gpu = (1 if quant else 2) + (3 if sampled else 0)
    command = dict(gpu_ms=gpu, wait_ms=gpu+0.5, encode_ms=0.25)
    calls = [dict(command, rows=32, wall_ms=gpu+1), dict(command, rows=1, wall_ms=gpu+1)]
    profile = dict(calls=calls, decoder_ms=2*(gpu+1), encoder_ms=1, first_id_ms=gpu+1)
    decoder = dict(tensor_dispatches=210, **{k: t*2 for k, t in command.items()})
    dispatch = {k: dict(calls=n, gpu_ms=n/1000) for k, n in stages.DISPATCHES.items()}
    samples = [dict(command=command, stages=dispatch)] if sampled else []
    events = [dict(history, index=0, prefill_rows=24, int8_calls=0),
              dict(target, index=1, prefill_rows=32, int8_calls=87 if quant else 0,
                   start_ns=1, end_ns=20_000_001, decoder=decoder, profile=profile, samples=samples)]
    return dict(slot=slot, variant=variant, name="case-0", events=events)


class Int8StagesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.control = Path(temp.name) / "control.jsonl"
        self.trace = Path(temp.name) / "trace.jsonl"
        self.card = dict(revision="pin", source="speech", cases={f"case-{i}": {} for i in range(30)})
        self.positions = [["case-0", 1]]
        backend = dict(revision="pin", device="metal:test", tensor_ops=True)
        self.header = dict(backend, source="speech", positions=self.positions,
                           pack=dict(variant="Int8", group=32, extra_bytes=769720320))
        history = dict(input="x", first="y", ids="z", partial="a", committed="b", steps=1, rows=8,
                       encoder_tensor=45, decoder_tensor=210, prefill=dict(rows=24), reused=0, final=False)
        target = dict(history, steps=2, rows=16, prefill=dict(rows=32))
        clips = [dict(name=k, ok=True, events=[history, target, dict(final=True)])
                 for k in self.card["cases"]]
        save(self.control, dict(backend, reuse_prefix=False), clips)
        self.history, self.target = history, target
        self.rows = [replay(i, v, history, target) for i, v in enumerate(stages.ORDER)]

    def report(self):
        save(self.trace, self.header, self.rows)
        return stages.analyze(self.card, self.positions, self.control, self.trace)

    def test_mamba_requires_parity_and_strict_improvements(self):
        header = dict(self.header, mamba_bytes=21*1536*3072*2, verified=480,
                      baseline=hashlib.sha256(self.control.read_bytes()).hexdigest())
        rows = [replay(i, v, self.history, self.target) for i, v in enumerate(stages.MAMBA_ORDER)]
        save(self.trace, header, rows)
        result = stages.analyze(self.card, self.positions, self.control, self.trace, mamba=True)
        self.assertFalse(result["combined"]["passed"])
        for change in (dict(mamba_bytes=0), dict(verified=479), dict(baseline="wrong")):
            save(self.trace, dict(header, **change), rows)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "preflight"):
                stages.analyze(self.card, self.positions, self.control, self.trace, mamba=True)
        times = [dict(mean_token=dict(gpu_ms=n), mean_event_ms=dict(decoder_ms=n+10))
                 for n in (7, 5, 6, 8)]
        self.assertTrue(stages.compare_mamba(times)["passed"])
        times[1]["mean_event_ms"]["decoder_ms"] = 16
        self.assertFalse(stages.compare_mamba(times)["passed"])

    def test_keep_sampled_commands_out_of_normal_wait(self):
        report = self.report()
        self.assertEqual((report["events_per_pass"], report["steps_per_pass"]), (2, 3))
        normal, counters = (report["passes"][i] for i in (1, 3))
        self.assertNotIn("dispatch", normal)
        self.assertEqual(normal["mean_token"]["wait_minus_gpu_ms"], 0.5)
        self.assertEqual(normal["mean_token"]["outside_encode_wait_ms"], 0.25)
        self.assertEqual(normal["mean_token"]["gpu_ms"], 1)
        self.assertEqual(counters["mean_token"]["gpu_ms"], 4)
        self.assertAlmostEqual(counters["dispatch"]["mean_ms"]["mlp"], 0.087)
        self.assertEqual(counters["int8_calls"], 87)

    def test_pool_dispatch_times_before_computing_shares(self):
        self.rows[4]["events"][1]["samples"][0]["stages"]["lm_head"]["gpu_ms"] += 1
        combined = self.report()["combined"]["Int8Counters"]
        self.assertEqual(combined["tokens"], 2)
        self.assertAlmostEqual(combined["share_percent"]["mlp"], 100 * 0.174 / 1.938)

    def test_check_inputs_before_the_first_target_and_ids_on_int8(self):
        for index, key in ((0, "input"), (0, "committed"), (1, "ids"), (1, "first"), (1, "partial")):
            event = self.rows[6]["events"][index]
            original = event[key]
            event[key] = "changed"
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"changed {key}"):
                self.report()
            event[key] = original

    def test_reject_wrong_dispatches_even_if_total_is_469(self):
        target = self.rows[4]["events"][1]
        target["int8_calls"] = 86
        with self.assertRaisesRegex(ValueError, "replacements"):
            self.report()
        target["int8_calls"] = 87
        sample = target["samples"][0]
        sample["stages"]["mlp_gate_up"]["calls"] -= 1
        sample["stages"]["mlp_down"]["calls"] += 1
        with self.assertRaisesRegex(ValueError, "dispatch mix"):
            self.report()

    def test_reject_misplaced_samples_or_invalid_clocks(self):
        target = self.rows[2]["events"][1]
        sample = target["samples"].pop()
        with self.assertRaisesRegex(ValueError, "counter coverage"):
            self.report()
        target["samples"].append(sample)
        sample["command"]["gpu_ms"] += 1
        with self.assertRaisesRegex(ValueError, "command timing"):
            self.report()
        sample["command"]["gpu_ms"] -= 1
        sample["stages"]["rms"]["gpu_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "incomplete token"):
            self.report()

    def test_reject_wrong_provenance_and_truncated_or_reordered_passes(self):
        self.header["pack"]["group"] = 128
        with self.assertRaisesRegex(ValueError, "weights"):
            self.report()
        self.header["pack"]["group"] = 32
        self.header["positions"] = [["case-0", 0]]
        with self.assertRaisesRegex(ValueError, "positions"):
            self.report()
        self.header["positions"] = self.positions
        self.rows[0], self.rows[7] = self.rows[7], self.rows[0]
        with self.assertRaisesRegex(ValueError, "order"):
            self.report()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "incomplete replay"):
            self.report()
