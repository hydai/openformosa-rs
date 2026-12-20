"""D131 checks for the two independent BAAB clocks and clip-indexed choices."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reference import blackbear_order as order
from test_blackbear_paced import playback, save


class OrderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        names = [f"clip-{i:02}" for i in range(30)]
        self.enterContext(patch.object(order, "D130_SLOWER", tuple(names[:8])))
        self.reference = json.dumps(dict(revision="pin", cases={
            name: dict(samples=20480, text_sha256="b"*64) for name in names
        })).encode()
        self.plan = dict(reference=hashlib.sha256(self.reference).hexdigest(), revision="pin",
                         device="metal:test", corpus="f"*64, short=names[:20], slower=names[:8], expected={})
        self.paths = []
        for offset in (0, 7):
            folder = self.root/f"offset-{offset}"
            folder.mkdir()
            for tag, cost in zip(("b1", "a1", "a2", "b2"), (75, 100, 103, 80), strict=True):
                both = tag.startswith("b")
                origin = 50000*len(self.paths)
                header = dict(revision="pin", reference=self.plan["reference"], device=self.plan["device"],
                              tensor_ops=True, trial="PacedOnce", profile=False, int8_mlp=True,
                              half_head=False, half_attention=both, prefetch_kv=both, attention_prefetch=both,
                              reuse_prefix=False, tile_prefix=False, fused_mlp=False, clip_offset=offset,
                              unix_ms=origin, clock_unix_ns=(origin+3)*order.bp.PER_MS,
                              verify_ms=1, model_ms=1, sessions_ms=1)
                rows = list(playback(0, tag, cost))
                for slot, clip in enumerate(rows):
                    index = (slot+offset) % 30
                    name = clip["name"] = names[index]
                    if index < 20:
                        clip["events"][-1]["steps"] = 8
                    expected = []
                    for j, e in enumerate(clip["events"]):
                        n = e["steps"]-1
                        e.update(int8_mlp_calls=n*87, half_attention_calls=n*88*both,
                                 prefetch_calls=n*22*both, half_head_calls=0, fused_mlp_calls=0,
                                 checkpointed=False, full_rows=32, ids_sha256=f"{index*10+j:064x}")
                        e["encoder"] = dict(e["encoder"], tensor_dispatches=45)
                        e["decoder"] = dict(e["decoder"], tensor_dispatches=210)
                        expected.append({k: e[k] for k in (*order.FIELDS, "ids_sha256", "full_rows")})
                    self.plan["expected"].setdefault(name, expected)
                path = folder/f"{tag}.jsonl"
                save(path, [header, *rows])
                self.paths.append(path)

    def analyze(self):
        return order.analyze(self.reference, self.root, self.plan)

    def test_rebuilt_timings_do_not_reselect_the_original_slow_tails(self):
        corpus = self.root/"corpus.jsonl"
        header = dict(revision="pin", source="test", tensor_ops=True, int8_mlp=True,
                      order=[None, "Attention", "Prefetch", "AttentionPrefetch"],
                      positions=[], device=self.plan["device"])
        traces = []
        for slot in range(4):
            for name, events in self.plan["expected"].items():
                for index, e in enumerate(events):
                    sig = dict(e, ids=e["ids_sha256"], reused=0, encoder_tensor=45, decoder_tensor=210)
                    traces.append(dict(slot=slot, name=name, index=index, signature=sig,
                                       differences=[], first_changed_id_index=None))
        save(corpus, [header, *traces])
        ref = json.dumps(dict(json.loads(self.reference), source="test")).encode()
        with patch.object(order.paced, "analyze", return_value=self.plan):
            plan = order.freeze(ref, None, self.paths[0].parent, corpus)
            self.assertEqual(plan["observed_on_rebuild"], [])
            self.assertEqual(plan["slower"], self.plan["slower"])
            traces[-1]["signature"]["ids"] = "e"*64
            save(corpus, [header, *traces])
            with self.assertRaisesRegex(ValueError, "invalid D130 token trace"):
                order.freeze(ref, None, self.paths[0].parent, corpus)

    def test_clip_identity_survives_rotation_and_wait_includes_previous_service(self):
        report = self.analyze()
        self.assertTrue(report["passed"])
        for result in report["offsets"].values():
            self.assertEqual(list(result["runs"]), ["b1", "a1", "a2", "b2"])
            pair = result["comparison"]
            self.assertEqual(pair["partial"]["saved_ms"], [25, 23])
            self.assertEqual(pair["final"]["saved_ms"], [50, 46])
            self.assertEqual(pair["final"]["repeat_delta_ms"], 6)
            for group, count in (("short", 20), ("long", 10), ("previously_slower", 8)):
                first, second = pair["groups"][group]
                self.assertEqual(first["events"], count)
                self.assertEqual(first["saved_ms"], 50*count)
                self.assertEqual(first["parts_ms"]["busy"], 25*count)
                self.assertEqual(second["saved_ms"], 46*count)
                self.assertEqual(second["parts_ms"]["decoder_gpu"], 0)

    def test_mismatch_in_one_rotated_run_or_both_arms_is_rejected(self):
        path = self.paths[4]
        header, rows = order.read(path)
        for field, value in (("clip_offset", 0), ("clip_offset", True), ("half_attention", False),
                             ("clock_unix_ns", 1), ("unix_ms", 0)):
            save(path, [dict(header, **{field: value}), *rows])
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.analyze()
        for key, value in (("ids_sha256", "d"*64), ("full_rows", 33), ("prefetch_calls", 0),
                           ("partial", "c"*64), ("due_ns", 0)):
            event = rows[0]["events"][1]
            old, event[key] = event[key], value
            save(path, [header, *rows])
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.analyze()
            event[key] = old
        rows[0], rows[1] = rows[1], rows[0]
        save(path, [header, *rows])
        with self.assertRaisesRegex(ValueError, "wrong request"):
            self.analyze()
        for p in self.paths[4:]:
            h, clips = order.read(p)
            clips.sort(key=lambda r: r["slot"])
            clips[0]["events"][0]["ids_sha256"] = "d"*64
            save(p, [h, *clips])
        with self.assertRaisesRegex(ValueError, "changed choices"):
            self.analyze()

    def test_one_failed_threshold_is_not_averaged_or_skipped(self):
        path = self.paths[-1]
        header, rows = order.read(path)
        for clip in rows:
            clip["events"][-1]["end_ns"] += 60*order.bp.PER_MS
        save(path, [header, *rows])
        report = self.analyze()
        self.assertTrue(report["offsets"]["0"]["comparison"]["final"]["passed"])
        self.assertFalse(report["offsets"]["7"]["comparison"]["final"]["passed"])
        self.assertFalse(report["passed"])
        path.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.analyze()
