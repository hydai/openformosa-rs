"""Timing, clock and output checks need no private speech files or GPU."""

import unittest

from reference import blackbear_profile as bp


def fixture(paired=False, rounds=4):
    # One full block and EOF share a deadline. EOF must still get its own service interval.
    cases = {f"clip-{i:02}": {"samples": 10240, "text_sha256": "a" * 64} for i in range(30)}
    rows = []
    base = 0
    for turn in range(rounds):
        timeline = bp.PAIRS[turn] if paired else "Continuous"
        rotation = turn // 2 if paired else turn
        for slot in range(30):
            if paired and (timeline == "Isolated" or slot == 0):
                base += 100
            due = base + bp.STEP_NS
            events = [
                dict(due_ns=due, start_ns=due + i, end_ns=due + i + 1,
                     partial="b" * 64, committed="a" * 64, steps=1, rows=8,
                     encoder=dict(tensor_dispatches=45, gpu_ms=0, encode_ms=0, wait_ms=0),
                     decoder=dict(tensor_dispatches=210, gpu_ms=0, encode_ms=0, wait_ms=0))
                for i in range(2)
            ]
            rows.append(dict(name=f"clip-{(slot + 7 * rotation) % 30:02}", mode="Incremental",
                             ok=True, round=turn, slot=slot, timeline=timeline, base_ns=base,
                             events=events))
            base = due
    return dict(trial="Paired" if paired else "Paced", tensor_ops=True), rows, dict(cases=cases)


class ProfileTests(unittest.TestCase):
    def test_soak_keeps_warmup_and_wraps_rotation_on_one_clock(self):
        header, rows, card = fixture(rounds=26)
        header["trial"] = "Soak"
        bp.check_run(header, rows, card, {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bp.check_run(header, rows[:-30], card, {})
        rows[30]["base_ns"] = 0
        with self.assertRaisesRegex(ValueError, "clock"):
            bp.check_run(header, rows, card, {})

    def test_single_pass_has_its_own_trial_and_keeps_all_deadlines(self):
        header, rows, card = fixture()
        signatures = {}
        bp.check_run(header, rows, card, signatures)
        once = dict(header, trial="PacedOnce")
        bp.check_run(once, rows[:30], card, signatures)
        for trial, size in ((once, 29), (once, 31), (once, 120), (header, 30)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "incomplete"):
                bp.check_run(trial, rows[:size], card, {})
        rows[1]["events"][0]["due_ns"] += 1
        with self.assertRaisesRegex(ValueError, "deadline"):
            bp.check_run(once, rows[:30], card, {})

    def test_carry_wakeup_and_service_are_separate(self):
        event = dict(due_ns=20, start_ns=80, end_ns=130)
        d = bp.delays(event, previous_end=75, isolated_end=0)
        self.assertEqual(d, dict(wait=60, service=50, delivery=110, busy=55, isolated=55))
        self.assertEqual(bp.delays(event, 75, 75)["isolated"], 110)
        with self.assertRaises(ValueError):
            bp.delays(event, 81, 0)

    def test_clear_carry_only_at_a_clip_boundary(self):
        header, rows, card = fixture()
        # A slow EOF holds up the next clip. Both events of that clip are fast.
        start = rows[0]["events"][-1]["start_ns"]
        end = start + 2 * bp.STEP_NS
        rows[0]["events"][-1]["end_ns"] = end
        for i, event in enumerate(rows[1]["events"]):
            event.update(start_ns=end + i, end_ns=end + i + 1)
        # Keep the following clip's origin on the fixed timeline.
        for i, event in enumerate(rows[2]["events"]):
            event.update(start_ns=end + 2 + i, end_ns=end + 3 + i)
        bp.check_run(header, rows, card, {})
        report = bp.aggregate(rows)["partial"]
        self.assertEqual((report["slow"], report["late"], report["late_due_to_previous"]),
                         (0, 1, 1))
        self.assertEqual(report["simulated_late_no_carry"], 0)

    def test_exact_deadline_is_on_time_and_one_id_has_no_token_calls(self):
        call = dict(rows=39, gpu_ms=2, encode_ms=1, wait_ms=3, wall_ms=5)
        event = dict(steps=1, rows=8, start_ns=0, end_ns=bp.STEP_NS, due_ns=0,
                     encoder=call, decoder=call,
                     profile=dict(encoder_ms=2, decoder_ms=6, first_id_ms=5, calls=[call]))
        event["delays"] = bp.delays(event, 0, 0)
        bp.check_profile(event)
        report = bp.summarize([event])
        self.assertEqual((report["late"], report["slow"], report["token_calls"]), (0, 0, 0))
        self.assertIsNone(report["token_ms"])
        event["decoder"] = dict(call, gpu_ms=4)
        with self.assertRaisesRegex(ValueError, "counters"):
            bp.check_profile(event)

    def test_compare_every_caption_across_different_orderings(self):
        signatures = {}
        bp.check_run(*fixture(), signatures)
        header, rows, card = fixture(True)
        bp.check_run(header, rows, card, signatures)
        rows[60]["events"][0]["partial"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "changed captions"):
            bp.check_run(header, rows, card, signatures)

    def test_eof_at_same_deadline_counts_as_queued_not_an_extra_partial(self):
        header, rows, card = fixture()
        bp.check_run(header, rows, card, {})
        result = bp.aggregate(rows)
        self.assertEqual(result["pending_behind_max"], 1)
        self.assertEqual(result["partial"]["events"], 120)
        self.assertEqual(result["final"]["events"], 120)

    def test_reject_truncation_and_moving_deadlines(self):
        header, rows, card = fixture(True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            bp.check_run(header, rows[:-1], card, {})
        rows[1]["base_ns"] += 1
        with self.assertRaisesRegex(ValueError, "clock changed"):
            bp.check_run(header, rows, card, {})

    def test_paced_rejects_unrequested_int8_dispatch(self):
        header, rows, card = fixture()
        rows[0]["events"][0]["int8_mlp_calls"] = 87
        with self.assertRaisesRegex(ValueError, "INT8 MLP count"):
            bp.check_run(header, rows, card, {})

    def test_profile_accepts_only_the_computed_rows_after_reuse(self):
        call = dict(rows=14, gpu_ms=2, encode_ms=1, wait_ms=3, wall_ms=5)
        event = dict(steps=1, rows=80, reused_rows=90, start_ns=0, end_ns=10_000_000,
                     decoder=call, profile=dict(encoder_ms=2, decoder_ms=6, first_id_ms=5, calls=[call]))
        bp.check_profile(event)
        event["reused_rows"] = 0
        with self.assertRaisesRegex(ValueError, "wrong prefill"):
            bp.check_profile(event)

    def test_isolated_must_wait_for_previous_final(self):
        header, rows, card = fixture(True)
        rows[31]["base_ns"] = rows[30]["events"][-1]["end_ns"] - 1
        with self.assertRaisesRegex(ValueError, "backlog crossed"):
            bp.check_run(header, rows, card, {})

    def test_concurrent_matches_only_whole_incremental_events_inside_overlap(self):
        def run(offset):
            rows = []
            call = dict(rows=40, gpu_ms=1, encode_ms=0, wait_ms=1, wall_ms=1)
            for i in range(14):
                turn, slot = divmod(i, 2)
                events = []
                for j in range(2):
                    start = (2 * i + j) * bp.PER_MS
                    events.append(dict(
                        due_ns=None, start_ns=start, end_ns=start + bp.PER_MS, steps=1,
                        partial="b" * 64, committed="a" * 64, rows=8, decoder=call,
                        profile=dict(encoder_ms=0, decoder_ms=1, first_id_ms=1, calls=[call])))
                rows.append(dict(name="zh-00", round=turn, slot=slot, ok=True, events=events,
                                 mode="Replay" if (turn + slot) % 2 else "Incremental"))
            return dict(trial="Compare", profile=True, clock_unix_ns=offset * bp.PER_MS), rows

        card = {"cases": {"zh-00": {"samples": 10240, "text_sha256": "a" * 64}}}
        runs = [run(i) for i in (0, 50, 51, 100)]
        result = bp.contention(runs, card)
        self.assertEqual(result["overlap_ms"], 27)
        self.assertEqual([r["events"] for r in result["runs"]], [6] * 4)
        runs[2] = run(80)
        with self.assertRaisesRegex(ValueError, "overlap"):
            bp.contention(runs, card)
