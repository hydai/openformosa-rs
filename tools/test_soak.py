"""D134 offline checks. No Apple hardware or model assets needed."""

import json
import tempfile
import unittest
from pathlib import Path

import bench_soak as trial
import soak_report as report


class SoakTests(unittest.TestCase):
    def test_completion_windows_exclude_inflight_and_count_equal_limits_as_failures(self):
        points = [(10+i, 100) for i in range(10)] + [(600, 400)]
        points += [(1200+i, 115) for i in range(9)] + [(1800, 600)]
        d = report.compare(points, 1800)
        self.assertEqual((d["first"]["n"], d["last"]["n"], d["all"]["n"]), (10, 9, 21))
        self.assertFalse(d["rate_pass"])
        self.assertFalse(d["p95_pass"])
        self.assertEqual(d["all"]["maximum"], 600)
        self.assertEqual(d["all"]["p95"], 400)
        self.assertTrue(report.delta(report.dist([10]), report.dist([11]))["p95_pass"])

    def test_minute_boundaries_and_incomplete_last_minute(self):
        streams = {"text": [(0, 4), (59.999, 5), (60, 6), (69, 9)]}
        rows = list(report.minute_rows([], 12, 69, streams))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["streams"]["text"]["n"], 2)
        self.assertEqual(rows[1]["streams"]["text"]["rate"], 1/9)
        self.assertEqual(rows[1]["hardware"], {"n": 0})

    def test_correctness_and_execution_device(self):
        result = dict(backend="metal:Apple M5 Max", model="v2", watermark="AudioSeal",
                      sample_rate=16000, cache_hit=True, sha256="digest")
        trial.check("v2", result, "digest")
        for change in ({"watermark": None}, {"cache_hit": False}, {"sha256": "other"},
                       {"backend": "cpu"}, {"sample_rate": 48000}, {"model": "v1"}):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                trial.check("v2", result | change, "digest")

    def test_incomplete_runs_and_smoke_are_never_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.jsonl"
            for end, smoke in ((False, False), (True, True)):
                log = [{"t": 0, "event": "setup", "smoke": smoke}]
                if end:
                    log.append({"t": 10, "event": "complete"})
                path.write_text("\n".join(map(json.dumps, log)))
                with self.assertRaises(ValueError):
                    report.report(path)

    def test_lifetime_checks_eviction_and_recovery(self):
        names = ["barbet", "flash", "sikadeer", "v2"]
        ev = dict(begin=[dict(t=0)], end=[dict(t=28801, recovery_ms=1,
                  cache=dict(loads=193, resident=["flash"]))])
        ev["idle"] = [dict(cycle=i, step=j, cache=dict(resident=[], pending=0, in_flight=0),
                           phys_mib=3) for i in range(48) for j in range(1, 11)]
        ev["empty"] = ev["recovered"] = [dict(cycle=i) for i in range(48)]
        ev["resident"] = [dict(cycle=i, cache=dict(resident=names, loads=4*(i+1)),
                               phys_mib=4) for i in range(48)]
        ev["warm_hit"] = ev["reload"] = [dict(t=i*600, kind=name, ms=1, cycle=i)
                                         for i in range(48) for name in names]
        ev["cancel"] = ev["disconnect"] = [dict(ms=2) for _ in range(48)]
        ev["sample"] = []
        out = {"minutes": {}}
        report.lifetime(out, ev)
        self.assertEqual(out["lifetime"]["cycles"], 48)
        self.assertEqual(len(out["minutes"]["lifetime"]), 480)
        ev["idle"][-1]["cache"]["resident"].append("flash")
        with self.assertRaisesRegex(ValueError, "idle cache"):
            report.lifetime(out, ev)
