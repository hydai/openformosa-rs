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

    def test_four_runs_require_explicit_int8_comparison(self):
        with self.assertRaisesRegex(ValueError, "third candidate"):
            paced.analyze(self.reference, self.root, int8_only=True)
        for tag in ("c1", "c2"):
            (self.root / f"{tag}.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            paced.analyze(self.reference, self.root)
        with self.assertRaisesRegex(ValueError, "select one"):
            paced.analyze(self.reference, self.root, prefix_pair=[], int8_only=True)
        report = paced.analyze(self.reference, self.root, self.baseline, int8_only=True)
        self.assertEqual(tuple(report["runs"]), paced.INT8_ORDER)
        self.assertEqual(list(report["candidates"]), ["int8_mlp"])
        self.assertEqual(report["candidates"]["int8_mlp"]["partial"]["saved_ms"], [25, 23])
        self.files["b2"][1]["events"][1]["int8_mlp_calls"] -= 1
        save(self.root / "b2.jsonl", self.files["b2"])
        with self.assertRaises(ValueError):
            paced.analyze(self.reference, self.root, self.baseline, int8_only=True)

    def prepare_half_head(self):
        for tag, data in self.files.items():
            path = self.root / f"{tag}.jsonl"
            if tag.startswith("c"):
                path.unlink()
                continue
            enabled = tag.startswith("b")
            data[0].update(int8_mlp=True, half_head=enabled)
            for clip in data[1:]:
                for e in clip["events"]:
                    tokens = e["steps"] - 1
                    e.update(int8_mlp_calls=87*tokens, half_head_calls=tokens if enabled else 0)
            save(path, data)

    def prepare_half_attention(self):
        self.prepare_half_head()
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            data[0].update(half_head=False, half_attention=tag.startswith("b"))
            for row in data[1:]:
                for event in row["events"]:
                    event.update(half_attention_calls=event["half_head_calls"]*88, half_head_calls=0)
                    event["encoder"] = dict(event["encoder"], tensor_dispatches=45)
                    event["decoder"] = dict(event["decoder"], tensor_dispatches=210)
            save(self.root / f"{tag}.jsonl", data)

    def prepare_fused_mlp(self):
        self.prepare_half_attention()
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            data[0].update(half_attention=False, fused_mlp=tag.startswith("b"))
            for row in data[1:]:
                for event in row["events"]:
                    count = (event["steps"]-1)*29 if tag.startswith("b") else 0
                    event.update(half_attention_calls=0, fused_mlp_calls=count)
            save(self.root / f"{tag}.jsonl", data)

    def prepare_int8_prefetch(self):
        self.prepare_fused_mlp()
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            enabled = tag.startswith("b")
            data[0].update(fused_mlp=False, prefetch_kv=enabled)
            for row in data[1:]:
                for event in row["events"]:
                    event.update(fused_mlp_calls=0, prefetch_calls=(event["steps"]-1)*22*enabled)
            save(self.root / f"{tag}.jsonl", data)

    def test_int8_prefetch_counts_only_single_token_attention(self):
        self.prepare_int8_prefetch()
        report = paced.analyze(self.reference, self.root, self.baseline, int8_prefetch=True)
        self.assertEqual(list(report["candidates"]), ["prefetch_kv"])
        for tag, run in report["runs"].items():
            self.assertEqual(run["int8_calls"], 30*9*87)
            self.assertEqual(run["prefetch_calls"], 30*9*22 if tag.startswith("b") else 0)
        result = report["candidates"]["prefetch_kv"]
        self.assertEqual(result["partial"]["saved_ms"], [25, 23])
        self.assertIn("at_p95", result)
        self.assertIn("delivery_parts", result["service_by_group"]["final"])
        with self.assertRaisesRegex(ValueError, "select one"):
            paced.analyze(self.reference, self.root, int8_prefetch=True, fused_mlp=True)
        with self.assertRaisesRegex(ValueError, "wrong backend"):
            paced.analyze(self.reference, self.root, int8_only=True)

    def test_reject_int8_prefetch_on_prefill_or_mixed_experiments(self):
        self.prepare_int8_prefetch()
        for tag, index, count in (("a1", 1, 22), ("b1", 0, 22), ("b2", 1, 21), ("b2", 1, None)):
            data = self.files[tag]
            event = data[1]["events"][index]
            old = event.pop("prefetch_calls")
            if count is not None:
                event["prefetch_calls"] = count
            save(self.root / f"{tag}.jsonl", data)
            with self.subTest(tag=tag, count=count), self.assertRaisesRegex(ValueError, "prefetch count"):
                paced.analyze(self.reference, self.root, int8_prefetch=True)
            event["prefetch_calls"] = old
            save(self.root / f"{tag}.jsonl", data)
        data = self.files["b1"]
        for flag in ("fused_mlp", "half_attention", "half_head", "profile", "reuse_prefix"):
            data[0][flag] = True
            save(self.root / "b1.jsonl", data)
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "invalid INT8 prefetch"):
                paced.bp.analyze(self.reference, [self.root / "b1.jsonl"])
            data[0][flag] = False
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            data[1]["events"][1]["decoder"]["tensor_dispatches"] -= 1
            save(self.root / f"{tag}.jsonl", data)
        with self.assertRaisesRegex(ValueError, "D129 prefill"):
            paced.analyze(self.reference, self.root, int8_prefetch=True)

    def prepare_attention_matrix(self):
        self.prepare_int8_prefetch()
        costs = (100, 88, 84, 74, 75, 76, 91, 102)
        for i, (tag, cost) in enumerate(zip(paced.ATTENTION_ORDER, costs, strict=True)):
            half = tag[0] in "hb"
            ahead = tag[0] in "pb"
            header = dict(self.files["a1"][0], half_attention=half, prefetch_kv=ahead,
                          attention_prefetch=half and ahead, unix_ms=50000*i,
                          clock_unix_ns=(50000*i+3)*PER_MS)
            data = [header, *playback(0, tag, cost)]
            for clip in data[1:]:
                clip["memory"]["peak_bytes"] = (300 if half else 1) * 2**20
                for e in clip["events"]:
                    n = e["steps"] - 1
                    e.update(int8_mlp_calls=n*87, half_attention_calls=n*88*half,
                             prefetch_calls=n*22*ahead, half_head_calls=0, fused_mlp_calls=0)
                    e["encoder"] = dict(e["encoder"], tensor_dispatches=45)
                    e["decoder"] = dict(e["decoder"], tensor_dispatches=210)
            self.files[tag] = data
            save(self.root / f"{tag}.jsonl", data)

    def test_attention_matrix_uses_each_controls_own_repeat_and_work(self):
        self.prepare_attention_matrix()
        report = paced.analyze(self.reference, self.root, self.baseline, attention_matrix=True)
        self.assertEqual(tuple(report["runs"]), ("a1", "h1", "p1", "b1", "b2", "p2", "h2", "a2"))
        for tag, run in report["runs"].items():
            self.assertEqual(run["int8_calls"], 30*9*87)
            self.assertEqual(run["prefetch_calls"], 30*9*22 if tag[0] in "pb" else 0)
            self.assertEqual(run["half_attention_calls"], 30*9*88 if tag[0] in "hb" else 0)
        pairs = report["candidates"]
        self.assertEqual(pairs["half_attention"]["partial"]["saved_ms"], [12, 11])
        self.assertEqual(pairs["prefetch_kv"]["partial"]["saved_ms"], [16, 26])
        both = pairs["attention_prefetch"]
        self.assertEqual(both["partial"]["saved_ms"], [26, 27])
        self.assertEqual(both["final"]["saved_ms"], [52, 54])
        self.assertTrue(both["partial"]["passed"] and both["final"]["passed"])
        adding_prefetch = pairs["both_vs_half_attention"]
        self.assertEqual(adding_prefetch["peak_delta_mib"], [0, 0])
        self.assertEqual(adding_prefetch["service_by_group"]["final"]["saved_ms"], [420, 480])
        self.assertEqual(set(adding_prefetch["at_p95"]["partial"]["runs"]), {"b1", "b2", "h1", "h2"})
        adding_half = pairs["both_vs_prefetch"]
        self.assertEqual(adding_half["peak_delta_mib"], [299, 299])
        self.assertEqual(adding_half["partial"]["saved_ms"], [10, 1])
        self.assertEqual(adding_half["partial"]["repeat_delta_ms"], 8)
        self.assertFalse(adding_half["partial"]["passed"])
        with self.assertRaisesRegex(ValueError, "select one"):
            paced.analyze(self.reference, self.root, attention_matrix=True, int8_prefetch=True)
        with self.assertRaisesRegex(ValueError, "unexpected attention"):
            paced.analyze(self.reference, self.root, half_attention=True)

    def test_attention_matrix_rejects_mislabeled_or_nonmatching_arms(self):
        self.prepare_attention_matrix()
        for tag, key, value in (("b1", "attention_prefetch", False), ("h1", "prefetch_kv", True),
                                ("p2", "half_attention", True), ("p1", "clock_unix_ns", 1),
                                ("a2", "tensor_ops", False)):
            data = self.files[tag]
            path = self.root / f"{tag}.jsonl"
            save(path, [dict(data[0], **{key: value}), *data[1:]])
            with self.subTest(tag=tag, key=key), self.assertRaises(ValueError):
                paced.analyze(self.reference, self.root, attention_matrix=True)
            save(path, data)
        for tag, key, value in (("a1", "prefetch_calls", 22), ("b2", "half_attention_calls", 0),
                                ("b1", "prefetch_calls", 0), ("p2", "partial", "c"*64)):
            data = self.files[tag]
            event = data[1]["events"][1]
            old, event[key] = event[key], value
            save(self.root / f"{tag}.jsonl", data)
            with self.subTest(tag=tag, key=key), self.assertRaises(ValueError):
                paced.analyze(self.reference, self.root, attention_matrix=True)
            event[key] = old
            save(self.root / f"{tag}.jsonl", data)
        (self.root / "h2.jsonl").unlink()
        with self.assertRaises(FileNotFoundError):
            paced.analyze(self.reference, self.root, attention_matrix=True)

    def test_fusion_changes_dispatches_but_keeps_both_int8_projections(self):
        self.prepare_fused_mlp()
        report = paced.analyze(self.reference, self.root, self.baseline, fused_mlp=True)
        self.assertEqual(list(report["candidates"]), ["fused_mlp"])
        for tag, run in report["runs"].items():
            self.assertEqual(run["int8_calls"], 30*9*87)
            self.assertEqual(run["half_head_calls"] + run["half_attention_calls"], 0)
            self.assertEqual(run["fused_mlp_calls"], 30*9*29 if tag.startswith("b") else 0)
        self.assertEqual(report["candidates"]["fused_mlp"]["partial"]["saved_ms"], [25, 23])
        self.assertIn("at_p95", report["candidates"]["fused_mlp"])
        groups = report["candidates"]["fused_mlp"]["service_by_group"]
        self.assertEqual([groups[k]["tokens"] for k in ("prefill_only", "steps_2_to_8", "final")],
                         [0, 30, 240])
        # EOF follows the last partial immediately. Its delivery savings include
        # both the preceding service and its own service, each exactly once.
        self.assertEqual(groups["final"]["saved_ms"], [750, 690])
        pieces = groups["final"]["delivery_parts"]
        self.assertEqual(pieces["busy"]["saved_ms"], [750, 690])
        self.assertEqual(pieces["decoder_gpu"]["saved_ms"], [0, 0])
        self.assertEqual([sum(p["saved_ms"][i] for p in pieces.values()) for i in range(2)],
                         [1500, 1380])
        with self.assertRaisesRegex(ValueError, "select one"):
            paced.analyze(self.reference, self.root, half_attention=True, fused_mlp=True)
        with self.assertRaisesRegex(ValueError, "backend changed"):
            paced.bp.analyze(self.reference, [self.root / "a1.jsonl", self.root / "b1.jsonl"])
        with self.assertRaisesRegex(ValueError, "wrong backend"):
            paced.analyze(self.reference, self.root, half_attention=True)

    def test_fused_mlp_splits_command_wait_and_checks_events_below_p95(self):
        self.prepare_fused_mlp()
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            event = data[1]["events"][1]
            event["decoder"].update(encode_ms=2, wait_ms=10, gpu_ms=8 if tag.startswith("a") else 6)
            save(self.root / f"{tag}.jsonl", data)
        summary = paced.analyze(self.reference, self.root, fused_mlp=True)["candidates"]["fused_mlp"]
        parts = summary["service_by_group"]["steps_2_to_8"]["delivery_parts"]
        self.assertEqual(parts["decoder_gpu"]["saved_ms"], [2, 2])
        self.assertEqual(parts["decoder_gpu"]["wins"], [1, 1])
        self.assertEqual(parts["decoder_wait_minus_gpu"]["saved_ms"], [-2, -2])
        self.assertEqual(parts["decoder_encode"]["saved_ms"], [0, 0])
        event["end_ns"] = event["start_ns"] + 5*PER_MS
        save(self.root / f"{tag}.jsonl", data)
        with self.assertRaisesRegex(ValueError, "exceed service"):
            paced.analyze(self.reference, self.root, fused_mlp=True)

    def test_reject_fused_prefill_wrong_counts_and_mixed_weights(self):
        self.prepare_fused_mlp()
        for tag, index, field, value in (
                ("a1", 1, "fused_mlp_calls", 29), ("b1", 0, "fused_mlp_calls", 29),
                ("b1", 1, "fused_mlp_calls", None), ("b1", 1, "fused_mlp_calls", 28),
                ("b2", 1, "half_head_calls", 1), ("b2", 1, "half_attention_calls", 88),
                ("b2", 1, "int8_mlp_calls", 58)):
            data = self.files[tag]
            event = data[1]["events"][index]
            old = event.pop(field)
            if value is not None:
                event[field] = value
            save(self.root / f"{tag}.jsonl", data)
            with self.subTest(tag=tag, field=field), self.assertRaises(ValueError):
                paced.analyze(self.reference, self.root, fused_mlp=True)
            event[field] = old
            save(self.root / f"{tag}.jsonl", data)
        for flag in ("half_attention", "half_head"):
            data = self.files["b1"]
            data[0][flag] = True
            save(self.root / "b1.jsonl", data)
            with self.assertRaisesRegex(ValueError, "invalid fused MLP trial"):
                paced.bp.analyze(self.reference, [self.root / "b1.jsonl"])
            data[0][flag] = False
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            data[1]["events"][1]["decoder"]["tensor_dispatches"] -= 1
            save(self.root / f"{tag}.jsonl", data)
        with self.assertRaisesRegex(ValueError, "D128 prefill"):
            paced.analyze(self.reference, self.root, fused_mlp=True)

    def test_attention_changes_only_qkvo_on_int8_tokens(self):
        self.prepare_half_attention()
        report = paced.analyze(self.reference, self.root, self.baseline, half_attention=True)
        self.assertEqual(list(report["candidates"]), ["half_attention"])
        for tag, run in report["runs"].items():
            self.assertEqual(run["int8_calls"], 30*9*87)
            self.assertEqual(run["half_head_calls"], 0)
            self.assertEqual(run["half_attention_calls"], 30*9*88 if tag.startswith("b") else 0)
        candidate = report["candidates"]["half_attention"]
        self.assertEqual(candidate["partial"]["saved_ms"], [25, 23])
        self.assertEqual(candidate["at_p95"]["final"]["same_events"], [True, True])
        with self.assertRaisesRegex(ValueError, "select one"):
            paced.analyze(self.reference, self.root, half_head=True, half_attention=True)
        with self.assertRaisesRegex(ValueError, "backend changed"):
            paced.bp.analyze(self.reference, [self.root / "a1.jsonl", self.root / "b1.jsonl"])
        with self.assertRaisesRegex(ValueError, "wrong backend"):
            paced.analyze(self.reference, self.root, half_head=True)

    def test_attention_rejects_missing_wrong_or_mixed_dispatches(self):
        self.prepare_half_attention()
        for tag, index, field, value in (
                ("a1", 1, "half_attention_calls", 88), ("b1", 0, "half_attention_calls", 88),
                ("b1", 1, "half_attention_calls", None), ("b1", 1, "half_attention_calls", 87),
                ("b2", 2, "half_head_calls", 1), ("b2", 1, "int8_mlp_calls", 0)):
            data = self.files[tag]
            event = data[1]["events"][index]
            old = event.pop(field)
            if value is not None:
                event[field] = value
            save(self.root / f"{tag}.jsonl", data)
            with self.subTest(tag=tag, index=index, field=field), self.assertRaises(ValueError):
                paced.analyze(self.reference, self.root, half_attention=True)
            event[field] = old
            save(self.root / f"{tag}.jsonl", data)
        data = self.files["b1"]
        data[0]["half_head"] = True
        save(self.root / "b1.jsonl", data)
        with self.assertRaisesRegex(ValueError, "invalid half attention trial"):
            paced.bp.analyze(self.reference, [self.root / "b1.jsonl"])

    def test_attention_rejects_shared_prefill_drift(self):
        self.prepare_half_attention()
        for tag in paced.INT8_ORDER:
            data = self.files[tag]
            data[1]["events"][1]["decoder"]["tensor_dispatches"] -= 1
            save(self.root / f"{tag}.jsonl", data)
        with self.assertRaisesRegex(ValueError, "D126 prefill"):
            paced.analyze(self.reference, self.root, half_attention=True)

    def test_short_tails_measure_preceding_block_independently(self):
        self.prepare_half_attention()
        header, *rows = self.files["b1"]
        paced.bp.check_run(header, rows, json.loads(self.reference), {})
        for i, gap in enumerate((33, 1)):
            rows[i]["name"] = f"mixed-0{i+3}"
            partial, final = rows[i]["events"][-2:]
            final["due_ns"] += gap * PER_MS
            final["delays"] = paced.bp.delays(final, partial["end_ns"], partial["end_ns"])
        report = paced.describe(header, rows)
        for key, gap in (("mixed_03", 33), ("mixed_04", 1)):
            tail = report[key]
            self.assertEqual((tail["gap_ms"], tail["busy_ms"]), (gap, 75-gap))
            self.assertEqual((tail["service_ms"], tail["delivery_ms"]), (75, 150-gap))

    def test_paired_half_head_keeps_int8_on_both_sides(self):
        self.prepare_half_head()
        report = paced.analyze(self.reference, self.root, self.baseline, half_head=True)
        self.assertEqual(list(report["candidates"]), ["half_head"])
        for tag, run in report["runs"].items():
            self.assertEqual(run["int8_calls"], 30*9*87)
            self.assertEqual(run["half_head_calls"], 30*9 if tag.startswith("b") else 0)
        self.assertEqual(report["candidates"]["half_head"]["partial"]["saved_ms"], [25, 23])
        with self.assertRaisesRegex(ValueError, "select one"):
            paced.analyze(self.reference, self.root, int8_only=True, half_head=True)
        with self.assertRaisesRegex(ValueError, "wrong backend"):
            paced.analyze(self.reference, self.root, int8_only=True)
        with self.assertRaisesRegex(ValueError, "backend changed"):
            paced.bp.analyze(self.reference, [self.root / "a1.jsonl", self.root / "b1.jsonl"])

    def test_delivery_partition_handles_ties_and_changes_of_percentile_event(self):
        self.prepare_half_head()
        candidate = self.files["b1"]
        # Two slower finals move the P95 rank into a new set of tied events.
        for row in candidate[1:3]:
            row["events"][-1]["end_ns"] += 5 * PER_MS
        candidate[1]["events"][-1]["decoder"] = dict(
            candidate[1]["events"][-1]["decoder"], gpu_ms=3, wait_ms=7, encode_ms=2)
        save(self.root / "b1.jsonl", candidate)
        report = paced.analyze(self.reference, self.root, self.baseline, half_head=True)
        final = report["candidates"]["half_head"]["at_p95"]["final"]
        self.assertEqual(final["same_events"], [False, True])
        self.assertEqual(final["runs"]["b1"]["ties"], 2)
        parts = final["runs"]["b1"]["mean_ms"]
        self.assertEqual(parts["decoder_gpu"], 2)
        self.assertEqual(parts["decoder_wait_minus_gpu"], 2)
        self.assertEqual(parts["busy"], 75)
        self.assertEqual(sum(parts.values()), 155)
        candidate[1]["events"][-1]["decoder"]["wait_ms"] = 2
        save(self.root / "b1.jsonl", candidate)
        with self.assertRaisesRegex(ValueError, "command interval"):
            paced.analyze(self.reference, self.root, half_head=True)

    def test_half_head_reject_wrong_control_or_dispatches(self):
        self.prepare_half_head()
        for tag, index, bad in (("a1", 1, 1), ("b1", 0, 1), ("b2", 1, 0), ("b1", 2, 7)):
            event = self.files[tag][1]["events"][index]
            old = event["half_head_calls"]
            event["half_head_calls"] = bad
            save(self.root / f"{tag}.jsonl", self.files[tag])
            with self.subTest(tag=tag, index=index), self.assertRaisesRegex(ValueError, "FP16 head"):
                paced.analyze(self.reference, self.root, half_head=True)
            event["half_head_calls"] = old
            save(self.root / f"{tag}.jsonl", self.files[tag])
        for field in ("int8_mlp", "half_head", "tensor_ops"):
            self.files["b2"][0][field] = False
            save(self.root / "b2.jsonl", self.files["b2"])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "wrong backend"):
                paced.analyze(self.reference, self.root, half_head=True)
            self.files["b2"][0][field] = True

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

    def prefix_pair(self, tensor=True):
        paths = []
        for reuse in (False, True):
            header = dict(device="metal:test", revision="pin", tensor_ops=tensor, reuse_prefix=reuse)
            diagnostics = []
            for slot, clip in enumerate(self.files["a1"][1:]):
                events = []
                for i, e in enumerate(clip["events"]):
                    prompt = 17 if i == 2 else 18
                    # The last 15 clips grow from exactly 64 to 65 prefill rows.
                    suffix = (38, 31, 6)[i] if slot >= 15 else 6
                    saved = 26 if i == 1 and reuse else 0
                    events.append(dict(
                        final=i == 2, prompt=prompt, rows=e["rows"], suffix=suffix, reused=saved,
                        common=(0, 26, 1)[i], shared_audio=i * 8, input="x", first="y", ids="z",
                        steps=e["steps"], partial=e["partial"], committed=e["committed"],
                        encoder_tensor=int(tensor), decoder_tensor=int(tensor),
                        prefill=dict(rows=prompt + e["rows"] + suffix - saved, wall_ms=9999)))
                diagnostics.append(dict(name=clip["name"], ok=True, events=events))
            path = self.root / f"prefix-{reuse}.jsonl"
            save(path, [header, *reversed(diagnostics)])
            paths.append(path)
        return paths

    def test_prefix_groups_use_clip_names_and_paced_times_only(self):
        candidate = self.files["c1"]
        candidate[1]["events"][1]["end_ns"] -= 2 * PER_MS
        save(self.root / "c1.jsonl", candidate)
        reverse = self.files["c2"]
        event = reverse[-1]["events"][1]
        event["decoder"] = dict(event["decoder"], gpu_ms=0.25)
        save(self.root / "c2.jsonl", reverse)
        report = paced.analyze(self.reference, self.root, prefix_pair=self.prefix_pair())
        tiles = report["candidates"]["reuse_prefix"]["tiles"]
        self.assertEqual(tiles["tile_rows"], 64)
        groups = tiles["groups"]
        self.assertEqual(set(groups), {"0", "1"})
        self.assertEqual(groups["0"]["events"], 15)
        self.assertEqual(groups["0"]["service"]["saved_ms"], [17, 195])
        self.assertEqual(groups["1"]["service"]["saved_ms"], [15, 195])
        self.assertEqual(groups["1"]["padded_rows_saved"], 15 * 64)
        self.assertEqual(groups["1"]["service"]["repeat_delta_ms"], 45)
        self.assertEqual(groups["0"]["decoder_gpu"]["saved_ms"], [0, 0])
        self.assertEqual(groups["1"]["decoder_gpu"]["saved_ms"], [0, 0.75])

    def test_metal_prefill_uses_sixteen_rows_per_tile(self):
        for tag, data in self.files.items():
            data[0]["tensor_ops"] = False
            for clip in data[1:]:
                for e in clip["events"]:
                    e["encoder"]["tensor_dispatches"] = e["decoder"]["tensor_dispatches"] = 0
            save(self.root / f"{tag}.jsonl", data)
        report = paced.analyze(self.reference, self.root, prefix_pair=self.prefix_pair(False))
        tiles = report["candidates"]["reuse_prefix"]["tiles"]
        self.assertEqual(tiles["tile_rows"], 16)
        self.assertEqual(tiles["groups"]["2"]["padded_rows_saved"], 30 * 32)

    def test_simulated_threshold_needs_the_previous_checkpoint(self):
        report = paced.analyze(self.reference, self.root, prefix_pair=self.prefix_pair())
        policies = report["candidates"]["reuse_prefix"]["tiles"]["simulated_min_rows"]
        self.assertEqual(policies["1"], dict(checkpoints=60, reuse_hits=30, smaller=15,
                                             padded_rows_saved=15 * 64))
        self.assertEqual(policies["64"], dict(checkpoints=30, reuse_hits=15, smaller=15,
                                              padded_rows_saved=15 * 64))
        self.assertEqual(policies["65"], dict(checkpoints=15, reuse_hits=0, smaller=0,
                                              padded_rows_saved=0))

    def tile_trials(self):
        control, reuse = self.prefix_pair()
        paths = [control, reuse, self.root / "tile.jsonl"]
        for option, path in zip("abc", paths):
            header, rows = paced.read(control if option == "c" else path)
            header.update(tile_prefix=option == "c", reuse_prefix=option != "a")
            for row in rows:
                saved = False
                for e in row["events"]:
                    full = e["prompt"] + e["rows"] + e["suffix"]
                    keep = not e["final"] and (option == "b" or (option == "c" and full >= 64))
                    e["checkpointed"] = keep
                    e["reused"] = e["common"] if saved and keep else 0
                    e["prefill"]["rows"] = full - e["reused"]
                    saved = keep
            save(path, [header, *rows])
            for turn in ("1", "2"):
                tag = option + turn
                trial = self.files[tag]
                trial[0].update(tile_prefix=option == "c", reuse_prefix=option != "a", int8_mlp=False)
                for clip, diag in zip(trial[1:], reversed(rows), strict=True):
                    for event, e in zip(clip["events"], diag["events"], strict=True):
                        event.update(int8_mlp_calls=0, reused_rows=e["reused"],
                                     checkpointed=e["checkpointed"],
                                     full_rows=e["prefill"]["rows"] + e["reused"])
                save(self.root / f"{tag}.jsonl", trial)
        return paths

    def test_tile_savings_use_independent_controls_and_keep_first_saves_separate(self):
        report = paced.analyze(self.reference, self.root, self.baseline, tile_trials=self.tile_trials())
        self.assertEqual(report["runs"]["b1"]["checkpoints"], 60)
        self.assertEqual(report["runs"]["c2"]["checkpoints"], 30)
        self.assertEqual(report["runs"]["c1"]["reuse_hits"], 15)
        self.assertEqual(report["candidates"]["tile_prefix"]["partial"]["repeat_delta_ms"], 3)
        pair = report["candidates"]["tile_vs_reuse"]
        self.assertEqual(pair["partial"]["repeat_delta_ms"], 5)
        self.assertEqual(pair["partial"]["saved_ms"], [-24, -10])
        self.assertFalse(pair["partial"]["passed"])
        self.assertEqual(pair["final"]["saved_ms"], [-48, -20])
        groups = pair["groups"]
        self.assertEqual({k: g["events"] for k, g in groups.items()},
                         dict(skip=30, save=15, reuse=15))
        self.assertEqual(groups["skip"]["service"]["saved_ms"], [-720, -300])
        # All 60 events in A1 tie at P95. Count even the clips that would skip saving.
        tail = report["runs"]["a1"]["partial"]["at_or_above_p95"]
        self.assertEqual(tail["by_tile_decision"], dict(skip=30, save=15, reuse=15))
        self.assertEqual(tail["steps_range"], [1, 2])
        self.assertEqual(tail["blocked"], 0)
        self.assertEqual(pair["distinct_tail_events"], 60)
        self.assertEqual(pair["distinct_mixed_tail_events"], 0)

    def test_reject_wrong_checkpoint_policy_or_diagnostic_variant(self):
        paths = self.tile_trials()
        with self.assertRaisesRegex(ValueError, "wrong checkpoint diagnostics"):
            paced.analyze(self.reference, self.root, tile_trials=paths[::-1])
        with self.assertRaisesRegex(ValueError, "wrong backend or candidate"):
            paced.analyze(self.reference, self.root)
        self.files["c2"][0]["tile_prefix"] = False
        save(self.root / "c2.jsonl", self.files["c2"])
        with self.assertRaisesRegex(ValueError, "wrong backend or candidate"):
            paced.analyze(self.reference, self.root, tile_trials=paths)

    def test_reject_changed_checkpoint_counts_or_input_even_if_captions_match(self):
        paths = self.tile_trials()
        trial = self.files["c1"]
        for index, field, bad, message in (
                (0, "checkpointed", False, "checkpoint decision"),
                (1, "reused_rows", 0, "unexpected reused"),
                (1, "full_rows", 66, "checkpoint work"),
                (2, "checkpointed", True, "checkpoint decision")):
            event = trial[-1]["events"][index]
            previous, event[field] = event[field], bad
            save(self.root / "c1.jsonl", trial)
            with self.subTest(field=field, index=index), self.assertRaisesRegex(ValueError, message):
                paced.analyze(self.reference, self.root, tile_trials=paths)
            event[field] = previous
        save(self.root / "c1.jsonl", trial)
        header, rows = paced.read(paths[2])
        rows[0]["events"][1]["first"] = "changed"
        save(paths[2], [header, *rows])
        with self.assertRaisesRegex(ValueError, "changed first"):
            paced.analyze(self.reference, self.root, tile_trials=paths)

    def test_skipping_an_update_and_changing_clips_both_clear_the_checkpoint(self):
        clips = [[(64, 0), (56, 0), (72, 1), (80, 1)], [(64, 0)]]
        self.assertEqual(paced.checkpoint_counts(clips, 64, 64),
                         dict(checkpoints=4, reuse_hits=1, smaller=1, padded_rows_saved=64))

    def test_reject_multi_chunk_before_simulating_checkpoint_choices(self):
        paths = self.prefix_pair()
        for path in paths:
            header, rows = paced.read(path)
            first = rows[0]["events"][0]
            first["suffix"] += 256
            first["prefill"]["rows"] += 256
            save(path, [header, *rows])
        with self.assertRaisesRegex(ValueError, "single prefill chunk"):
            paced.analyze(self.reference, self.root, prefix_pair=paths)

    def test_reject_mismatched_prefix_logs(self):
        with self.assertRaisesRegex(ValueError, "wrong prefix backend"):
            paced.analyze(self.reference, self.root, prefix_pair=self.prefix_pair(False))
        paths = self.prefix_pair()
        header, rows = paced.read(paths[1])
        rows[0]["events"][1]["ids"] = "changed"
        save(paths[1], [header, *rows])
        with self.assertRaisesRegex(ValueError, "changed ids"):
            paced.analyze(self.reference, self.root, prefix_pair=paths)

    def test_matching_prefix_pair_must_also_match_the_paced_run(self):
        for field, value, reason in (("partial", "0"*64, "captions"),
                                     ("decoder_tensor", 2, "dispatch")):
            paths = self.prefix_pair()
            for path in paths:
                header, rows = paced.read(path)
                rows[0]["events"][1][field] = value
                save(path, [header, *rows])
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                paced.analyze(self.reference, self.root, prefix_pair=paths)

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
