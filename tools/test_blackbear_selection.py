"""D118 regressions without Metal or audio."""
import unittest

from reference.blackbear_selection import host, screen, split


def command(rows):
    # Commit returns midway through GPU execution.
    return dict(rows=rows, wall_ms=15., encode_ms=1., gpu_ms=8., read_ms=.2, finite_ms=.3,
                select_ms=.5, wait_ms=12., window=dict(submit_end_ms=6., gpu_start_ms=2.,
                                                       gpu_end_ms=10., returned_ms=12.))


def trials():
    for turn in range(4):
        for group in range(3):
            kind = (turn + group) % 3
            for slot, wall in enumerate((100, 98, 99, 101)):
                enabled = slot in (1, 2)
                gpu, ahead = enabled and kind != 1, enabled and kind != 0
                for event, steps in (("partial", 14), ("final", 35)):
                    yield dict(round=turn, slot=slot, kind=kind, event=event, steps=steps,
                               policy=dict(gpu=gpu, ahead=ahead), wall_ms=wall,
                               ids="a"*64, text="b"*64, stats=dict(
                                   commits=steps, prepared=steps*ahead, picks=steps*gpu,
                                   discarded=int(ahead), gpu_ms=90., encode_ms=2.))


class SelectionTests(unittest.TestCase):
    def test_wait_and_commit_do_not_inflate_costs(self):
        call = command(1)
        parts, other = split(call)
        self.assertEqual(sum(parts.values()), 15.)
        self.assertEqual(parts["other"], 1.)
        self.assertEqual(other, dict(wall=15., wait=12., commit=6.))
        call["window"]["gpu_end_ms"] = 13.
        with self.assertRaisesRegex(ValueError, "window"):
            split(call)
        with self.assertRaisesRegex(ValueError, "overlap"):
            split(dict(command(1), wall_ms=13.))

    def test_prefill_and_token_are_disjoint(self):
        rows = []
        for turn in range(8):
            pair = [dict(round=turn, event=event, calls=[command(n)] + [command(1)]*count)
                    for event, n, count in (("partial", 148, 13), ("final", 128, 34))]
            rows.extend(pair[::-1] if turn % 2 else pair)
        report = host(rows)
        self.assertEqual((report["prefill"]["calls"], report["token"]["calls"]), (16, 376))
        self.assertAlmostEqual(sum(v["percent"] for v in report["token"]["partition"].values()),
                               100.)
        rows[1]["calls"].pop()
        with self.assertRaisesRegex(ValueError, "workload"):
            host(rows)

    def test_one_direction_equal_to_noise_fails_the_pair(self):
        rows = list(trials())
        self.assertTrue(screen(rows)["both"]["passed"])
        for row in rows:
            if (row["kind"], row["slot"], row["event"]) == (2, 2, "final"):
                row["wall_ms"] = 100
                row["stats"]["gpu_ms"] = 94
        result = screen(rows)["both"]
        self.assertEqual(result["final"]["saved_ms"], [2, 1])
        self.assertTrue(result["partial"]["passed"])
        self.assertFalse(result["passed"])

    def test_reject_changed_work_or_outputs(self):
        for key, value in (("slot", 2), ("ids", "c"*64), ("text", "d"*64), ("wall_ms", 89.)):
            rows = list(trials())
            rows[2][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                screen(rows)
        for key in ("commits", "prepared", "picks", "discarded"):
            rows = list(trials())
            rows[18]["stats"][key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "submissions"):
                screen(rows)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            screen(rows[:-1])
