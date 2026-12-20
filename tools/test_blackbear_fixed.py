"""D133. Synthetic data only."""
import copy
import unittest

from reference import blackbear_fixed as fixed
from test_blackbear_head_windows import sample


class FixedTests(unittest.TestCase):
    def test_draft_bound_excludes_prefill_and_counts_the_verifier(self):
        events = [dict(steps=m+1, draft=m, matched=m) for m in (0, 1, 2, 8, 11)]
        stats = fixed.draft_report(events)
        self.assertEqual((stats["calls"], stats["max_calls_saved"], stats["median_matched"]), (22, 15, 2))
        self.assertEqual(fixed.draft_report(events[:1])["fraction"], 0)
        self.assertEqual(fixed.draft_report(events, 4)["max_calls_saved"], 7)

    def test_reject_draft_leakage_and_altered_work(self):
        e, target = sample(3, 1, 100, 150)
        e.update(token_dispatches=938, fused_mlp_calls=0, attention_calls=176, prefetch_calls=44,
                 draft=3, matched=2)
        out = fixed.measure(e, target, True, 100, 150)
        self.assertEqual((out["first"], out["later_wait"], out["later_gpu"]), (.5, .5, 1))
        for change in (dict(index=0), dict(draft=1), dict(matched=3), dict(matched=-1),
                       dict(due_ns=99), dict(start_ns=149), dict(windows=[]),
                       dict(prefetch_calls=22), dict(signature=dict(e["signature"], ids="changed"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                fixed.measure(dict(e, **change), target, True, 100, 150)
        final = copy.deepcopy(e)
        final["signature"]["final"] = True
        with self.assertRaisesRegex(ValueError, "draft"):
            fixed.measure(final, dict(target, final=True), True, 100, 150)

    def test_no_single_row_has_no_onset(self):
        e, target = sample(1, 0, 100, 100)
        e.update(token_dispatches=0, fused_mlp_calls=0, attention_calls=0, prefetch_calls=0,
                 draft=0, matched=0)
        self.assertIsNone(fixed.measure(e, target, False, 100, 0)["first"])

    def test_prefix_and_vocabulary_are_independent(self):
        e, target = sample(3, 1, 100, 150)
        e.update(token_dispatches=938, fused_mlp_calls=0, attention_calls=0,
                 prefetch_calls=0, draft=0, matched=0, checkpointed=True)
        e["signature"]["reused"] = 12
        e["profile"]["calls"][0]["rows"] -= 12
        fixed.measure(e, target, False, 100, 150, keep=True, reused=12)
        with self.assertRaisesRegex(ValueError, "prefix"):
            fixed.measure(e, target, False, 100, 150)
        e["signature"]["reused"] = 0
        e["profile"]["calls"][0]["rows"] += 12
        e.update(checkpointed=False, prefetch_calls=44, head_calls=2)
        fixed.measure(e, target, False, 100, 150, head=True)
        with self.assertRaisesRegex(ValueError, "work"):
            fixed.measure(e, target, True, 100, 150)

    def test_both_directions_and_deadlines_matter(self):
        order = fixed.PAIRS["prefix"]
        reports = {tag: dict(partial_p95_ms=n, final_p95_ms=n, overdue=0)
                   for tag, n in zip(order, [10, 8, 9, 11], strict=True)}
        self.assertTrue(fixed.compare(reports, order)["passed"])
        reports["r2"]["overdue"] = 1
        self.assertFalse(fixed.compare(reports, order)["passed"])
        reports["r2"].update(overdue=0, final_p95_ms=10)
        self.assertFalse(fixed.compare(reports, order)["passed"])

    def test_rejection_must_include_restore_and_complete_serial_retry(self):
        _, target = sample(10, 3, 100, 100)
        a = dict(offered=0, checked=0, accepted=0, singles=9, restores=0, gpu_ms=5, wall_ms=6)
        d = dict(a, offered=8, checked=8, restores=1, wall_ms=7)
        row = dict(signature=target, order="ADDA", runs=[a, d, d, a])
        expected = dict(draft=11, matched=7)
        runs = fixed.block_stats(row, target, expected, 0)
        self.assertEqual(fixed.block_report([runs])["net_calls_saved"], -2)
        for change in (dict(singles=8), dict(accepted=7), dict(restores=0), dict(gpu_ms=9)):
            bad = dict(row, runs=[a, d, dict(d, **change), a])
            with self.subTest(change=change), self.assertRaises(ValueError):
                fixed.block_stats(bad, target, expected, 0)
