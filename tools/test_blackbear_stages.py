"""D115 log integrity and A/B aggregation without a model or Metal device."""

import json
import tempfile
import unittest
from pathlib import Path

from reference import blackbear_stages as stages


class StageTests(unittest.TestCase):
    def test_alternate_orders_and_control_noise(self):
        report = stages.savings([[100, 92, 88, 104], [102, 90, 92, 100]])
        self.assertEqual(report["baseline_ms"], 101.5)
        self.assertEqual(report["repeat_delta_ms"], 3)
        self.assertEqual(report["saved_ms"], [10.5, 11.5])

    def test_incomplete_stage_rejected(self):
        counters = {k: {"gpu_ms": 1, "calls": 1}
                    for names in stages.GROUPS.values() for k in names}
        counters["mlp_gate_up"]["calls"] += 469 - len(counters)
        result = stages.stage_times([{"stages": counters}])
        self.assertAlmostEqual(sum(result["share_percent"].values()), 100)
        del counters["last_row"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            stages.stage_times([{"stages": counters}])

    def test_probe_uses_actual_order_and_rejects_changed_outputs(self):
        header = dict(tensor_ops=True, device="metal:test", revision="pin")
        rows = []
        order = ["Control", "Ahead4", "Ahead8", "Ahead16", "Control"]
        times = dict(zip(order, (50, 48, 46, 47, 50)))
        for turn in range(8):
            for slot, mode in enumerate(order if turn % 2 == 0 else reversed(order)):
                for event, steps in (("partial", 14), ("final", 35)):
                    calls = [dict(rows=32, gpu_ms=2)] + [dict(rows=1, gpu_ms=1)] * (steps - 1)
                    rows.append(dict(round=turn, slot=slot, event=event, steps=steps, variant=mode,
                                     ids=event, text=event, samples=[],
                                     profile=dict(calls=calls, decoder_ms=times[mode])))

        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "probe"

            def read():
                log.write_text("\n".join(map(json.dumps, [header] + rows)), encoding="utf-8")
                return stages.probe(log)

            report = read()
            for event in ("partial", "final"):
                for direction in ("forward", "reverse"):
                    self.assertEqual(report[event][direction]["decoder"]["saved_ms"], [2, 4, 3])
            rows[12]["slot"] = 3
            with self.assertRaisesRegex(ValueError, "schedule"):
                read()
            rows[12]["slot"] = 1
            rows[12]["ids"] = "changed"
            with self.assertRaisesRegex(ValueError, "decoder mismatch"):
                read()

    def test_sweep_work_output_and_dispatch_are_paired(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / str(i) for i in range(4)]

            def write(i, *, text="same", count=None, times=(100, 90, 92, 101), tensor=45,
                      int8=False, prefix=False):
                enabled = i in (1, 2)
                header = dict(device="gpu", tensor_ops=True, trial="Sweep", profile=False,
                              prefetch_kv=enabled and not int8 and not prefix, int8_mlp=enabled and int8,
                              reuse_prefix=enabled and prefix,
                              reference="card", revision="pin",
                              verify_ms=1, model_ms=2, sessions_ms=3)
                event = dict(steps=2, rows=8,
                             partial=text, committed="stable", due_ns=None,
                             decoder=dict(tensor_dispatches=210, split_attention_calls=0, gpu_ms=1),
                             encoder=dict(tensor_dispatches=tensor, gpu_ms=1),
                             prefetch_calls=22 * header["prefetch_kv"] if count is None else count)
                if int8:
                    event["int8_mlp_calls"] = 87 * enabled
                with paths[i].open("w", encoding="utf-8") as log:
                    print(json.dumps(header), file=log)
                    for slot in range(30):
                        events = [dict(event, start_ns=t, end_ns=t+times[i])
                                  for t in range(8000*slot, 8000*(slot+1), 1000)]
                        if enabled and prefix:
                            for item in events[1:-1]:
                                item["reused_rows"] = 26
                        print(json.dumps(dict(name=str(slot), slot=slot, ok=True, mode="Incremental",
                                              memory=dict(peak_bytes=0), events=events)), file=log)

            for i in range(4):
                write(i)
            report = stages.sweep(paths)
            self.assertEqual([p["wins"] for p in report["pairs"]], [30, 30])
            self.assertTrue(all(p["passed"] for p in report["pairs"]))
            self.assertTrue(report["passed"])
            self.assertEqual(report["groups"]["other"]["single_tokens"], 240)
            self.assertAlmostEqual(report["groups"]["other"]["forward_percent"], 10)
            self.assertEqual(report["runs"][1]["prefill_only_events"], 0)
            self.assertAlmostEqual(report["groups"]["other"]["reverse_saved_ms"],
                                   report["pairs"][1]["saved_ms"])
            baseline = Path(directory) / "baseline"
            header, rows = stages.read(paths[0])
            header["trial"] = "Paced"
            baseline.write_text("\n".join(map(json.dumps, [header] + rows[::-1] * 4)), encoding="utf-8")
            self.assertTrue(stages.sweep(paths, baseline)["checked_paced"])
            write(1, times=(100, 99, 92, 101))
            self.assertFalse(stages.sweep(paths)["passed"])  # ties the repeat delta
            write(1, tensor=0)
            with self.assertRaisesRegex(ValueError, "backend"):
                stages.sweep(paths)
            write(1, count=0)
            with self.assertRaisesRegex(ValueError, "prefetch count"):
                stages.sweep(paths)
            write(1, text="different")
            with self.assertRaisesRegex(ValueError, "different work"):
                stages.sweep(paths)
            with self.assertRaisesRegex(ValueError, "paced output"):
                stages.sweep(paths, baseline)
            for i in range(4):
                write(i, int8=True)
            with self.assertRaisesRegex(ValueError, "wrong run"):
                stages.sweep(paths)
            report = stages.sweep(paths, baseline, int8_mlp=True)
            self.assertTrue(report["passed"])
            self.assertEqual([r["calls"] for r in report["runs"]], [0, 20880, 20880, 0])
            paths[1].write_text(paths[1].read_text().replace('"int8_mlp_calls": 87',
                                                             '"int8_mlp_calls": 86', 1))
            with self.assertRaisesRegex(ValueError, "INT8 MLP count"):
                stages.sweep(paths, int8_mlp=True)
            for i in range(4):
                write(i, prefix=True)
            report = stages.sweep(paths, baseline, reuse_prefix=True)
            self.assertEqual([r["reused_rows"] for r in report["runs"]], [0, 4680, 4680, 0])
            with self.assertRaisesRegex(ValueError, "wrong run"):
                stages.sweep(paths)
            paths[1].write_text(paths[1].read_text().replace('"reused_rows": 26',
                                                             '"reused_rows": 0', 1))
            with self.assertRaisesRegex(ValueError, "reused rows"):
                stages.sweep(paths, reuse_prefix=True)
