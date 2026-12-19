"""Synthetic D117 checks independent of the private speech corpus."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from reference.blackbear_prefix import compare_clip, first_id
from reference.blackbear_profile import check_reuse


def clips():
    events = []
    for i, (audio, shared, common, prompt) in enumerate(((8, 0, 0, 18), (16, 8, 26, 18),
                                                         (17, 16, 1, 17))):
        events.append(dict(final=i == 2, prompt=prompt, rows=audio, suffix=6, shared_audio=shared,
                           common=common, input="x", first="y", ids="z", steps=3, partial="p",
                           committed="c", encoder_tensor=45, decoder_tensor=210, reused=0,
                           prefill=dict(rows=audio + prompt + 6)))
    base = dict(name="clip", ok=True, events=events)
    variant = deepcopy(base)
    variant["events"][1].update(reused=26, prefill=dict(rows=14))
    return base, variant


class PrefixTests(unittest.TestCase):
    def test_first_id_requires_both_orders_beyond_repeat_drift(self):
        lengths = [32, 40, 48, 56, 64, 72, 80, 88, 96, 124, 132, 140, 148]
        trials = []
        for tensor in (False, True):
            for turn in range(16):
                enabled = turn % 4 in (1, 2)
                time = (100, 95, 96 if tensor else 100, 101)[turn % 4]
                events = [dict(rows=n, first_id_ms=time, gpu_ms=10,
                               reused=18 + 8*i if enabled and i else 0)
                          for i, n in enumerate(lengths)]
                trials.append(dict(turn=turn, reuse=enabled, tensor_ops=tensor, device="test",
                                   revision="fixed", events=events))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "first.jsonl"
            path.write_text("\n".join(map(json.dumps, trials)), encoding="utf-8")
            report = first_id(path)
            self.assertFalse(report["metal"]["all"]["passed"])
            self.assertTrue(report["tensor_ops"]["all"]["passed"])
            self.assertEqual(report["tensor_ops"]["129+"]["saved_ms"], [15, 15])
            trials[3]["reuse"] = True
            path.write_text("\n".join(map(json.dumps, trials)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "schedule"):
                first_id(path)

    def test_exact_rows_can_shrink_without_saving_a_tile(self):
        counts = compare_clip(*clips(), True)
        self.assertEqual((counts["hits"], counts["reused"], counts["smaller"]), (1, 26, 0))
        self.assertEqual(counts["padded_rows"], counts["padded_new_rows"])
        self.assertEqual(counts["final_shared_audio"], 16)
        self.assertEqual(counts["final_common"], 1)

    def test_same_caption_cannot_hide_different_inputs_scores_or_ids(self):
        for key in ("input", "first", "ids", "partial", "committed"):
            a, b = clips()
            b["events"][1][key] = "other"
            with self.assertRaisesRegex(ValueError, "changed " + key):
                compare_clip(a, b, True)

    def test_never_resume_after_an_instruction_change_or_through_a_suffix(self):
        for i, common in ((1, 27), (2, 17)):
            a, b = clips()
            for clip in (a, b):
                clip["events"][i]["common"] = common
            if i == 1:
                b["events"][i].update(reused=27, prefill=dict(rows=13))
            with self.assertRaisesRegex(ValueError, "boundary|overlap"):
                compare_clip(a, b, True)

    def test_counters_for_full_replay_reset_at_each_boundary(self):
        events = [dict(rows=8), dict(rows=16, reused_rows=26), dict(rows=17)]
        check_reuse(events, True)
        with self.assertRaisesRegex(ValueError, "reused rows"):
            check_reuse(events, False)
        for i in range(3):
            bad = deepcopy(events)
            bad[i]["reused_rows"] = 1
            with self.assertRaisesRegex(ValueError, "reused rows"):
                check_reuse(bad, True)
