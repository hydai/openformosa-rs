"""Protect the speech length diagnosis against incomplete or changed draws."""

from hashlib import sha256
import struct
import unittest

from reference import trace_tts_lengths as trace


class LengthTests(unittest.TestCase):
    def test_stop_uses_first_eligible_hit_and_includes_threshold(self):
        self.assertIsNone(trace.stopping([0.8, 0.7, 0.9, 0.4999]))
        self.assertEqual(trace.stopping([1., 0., 1., 0.5, 0.9]), 4)
        for value in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                trace.stopping([value])

    def test_quantized_comparison_ignores_unshared_steps(self):
        self.assertIsNone(trace.first_bin([[1], [2]], [[1]]))
        self.assertEqual(trace.first_bin([[1, 0], [2, 3]], [[1, 0], [2, 4]]), (1, 1))
        with self.assertRaises(ValueError):
            trace.first_bin([[1]], [[1, 2]])

    def test_natural_stop_can_shorten_draws_but_never_change_a_shared_value(self):
        for a, b in [(b"abc", b"abcde"), (b"abcde", b"abc")]:
            trace.check_prefix(a, b)
        for a, b in [(b"", b"abc"), (b"abc", b"aXcde")]:
            with self.assertRaises(ValueError):
                trace.check_prefix(a, b)

    def test_replay_checks_order_count_and_exact_fp32_input(self):
        values = [struct.pack("<2f", i, -i) for i in (1, 2)]
        rows = [dict(row=i, native=[0.25, -0.5], used=sha256(x).hexdigest())
                for i, x in enumerate(values)]
        draws = b"".join(values)
        self.assertEqual(trace.check_draws(rows, 2, draws), struct.pack("<2f", 0.25, -0.5) * 2)
        for bad, data in [(rows[::-1], draws), (rows[:1], draws), (rows, draws[::-1]),
                          (rows, draws[:-1]), ([], b"")]:
            with self.assertRaises(ValueError):
                trace.check_draws(bad, 2, data)
