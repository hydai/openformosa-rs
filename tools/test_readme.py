"""Keep both landing pages in sync with the pinned model and benchmark report."""

import json
import re
import shlex
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def speedups(report, device):
    section = report.split(f"## {device}\n", 1)[1].split("\n##", 1)[0]
    return dict(re.findall(r"^\| ([^|]+) \| .* \| ([\d.]+×) \|$", section, re.M))


class ReadmeTests(unittest.TestCase):
    def test_speedups_match_report(self):
        report = read("docs/benchmarks.md")
        cpu, gpu = speedups(report, "CPU"), speedups(report, "GPU")
        self.assertEqual(len(cpu), 6)
        self.assertEqual(cpu.keys(), gpu.keys())
        for page in ("README.md", "README.en.md"):
            rows = re.findall(r"^\| ([^|]+) \| ([\d.]+×) \| ([\d.]+×) \|$", read(page), re.M)
            self.assertCountEqual(rows, [(name, cpu[name], gpu[name]) for name in cpu], page)

    def test_commands_and_demo_assets_match(self):
        zh, en = read("README.md"), read("README.en.md")
        self.assertIn("](README.en.md)", zh)
        self.assertIn("](README.md)", en)
        for pattern in (r"```(?:sh|text)\n(.*?)\n```", r"\]\(([^)]+/demos/[^)]+)\)"):
            matches = re.findall(pattern, zh, re.S)
            self.assertTrue(matches)
            self.assertCountEqual(matches, re.findall(pattern, en, re.S))

    def test_quick_start_download_matches_manifest(self):
        pin = json.loads(read("references/barbet-sft.json"))
        lines = read("README.md").replace("\\\n", " ").splitlines()
        command = next(line for line in lines if line.startswith("hf download "))
        args = shlex.split(command)[2:]
        self.assertEqual(args.pop(0), pin["repo"])
        self.assertEqual(args[args.index("--revision") + 1], pin["revision"])
        for flag in ("--revision", "--local-dir"):
            i = args.index(flag)
            del args[i:i + 2]
        self.assertCountEqual(args, pin["files"])
