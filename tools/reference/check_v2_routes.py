"""Compare resident V2 GPU routes with the D79 waveform and frame checks on M5 Max."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time


CASES = Path("tests/fixtures/bluemagpie-v2-routes.json")
FULL = ["--device", "tensor", "--flow-tile", "16x32", "--overlap-voice"]


def check(case, arm, result, path):
    t = result["timing"]
    tensor, small = arm != "metal", arm == "fast"
    if not (result["ok"] and result["watermark"] == "AudioSeal"
            and result["sample_rate"] == 16000 and not (result["pad"] or result["overflow"])
            and [result[k] for k in ("seed", "steps", "cfg")] == [17, 8, 2.5]
            and result["device"] == ("tensor" if tensor else "metal")
            and result["voice_backend"] == "cpu" and t["voice_overlap"] == small
            and t["flow_frames"] == case["frames"]
            and t["flow_tensor_dispatches"] == (592 * len(case["frames"]) if tensor else 0)
            and t["flow_small_dispatches"] == (case["short_tiles"] if small else 0)
            and result["wav"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() == case["wav"]
            and math.isfinite(t["synthesis_ms"]) and t["synthesis_ms"] > 0):
        raise ValueError(f"unexpected {arm} route or output for {case['name']}: {result}")
    return t["synthesis_ms"]


def order(names, i, j):
    sequence = names if (i + j) % 2 == 0 else names[::-1]
    if len(names) == 3 and i >= 0:
        offset = (i // 2 + j) % 3
        return sequence[offset:] + sequence[:offset]
    return sequence


def run(binary, rounds, gaps, explicit, generic):
    cases = json.loads(CASES.read_text())
    paths = {"metal": ["--device", "metal"]}
    if generic:
        paths["tensor"] = ["--device", "tensor"]
    paths["fast"] = FULL if explicit else []
    env = dict(os.environ, RAYON_NUM_THREADS="4", OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4")
    with tempfile.TemporaryDirectory(dir=".local") as out, ExitStack() as stack:
        workers = {
            k: stack.enter_context(subprocess.Popen(
                [binary, "tts-v2", "--assets", ".local", "--batch", *flags],
                text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
            )) for k, flags in paths.items()
        }
        for gap in gaps:
            pairs = []
            for i in range(-1, rounds):
                for j, case in enumerate(cases):
                    times = {}
                    for k in order(list(paths), i, j):
                        proc = workers[k]
                        path = Path(out) / f"{gap}-{i}-{j}-{k}.wav"
                        if i >= 0 and gap:
                            time.sleep(gap / 1000)
                        request = dict(text=case["text"], output=str(path), options=case["options"])
                        print(json.dumps(request), file=proc.stdin, flush=True)
                        result = json.loads(proc.stdout.readline())
                        times[k] = check(case, k, result, path)
                        print(json.dumps(dict(gap=gap, round=i, name=case["name"], arm=k,
                                              explicit=explicit, result=result)), flush=True)
                    if i >= 0:
                        pairs.append(times)
            for k in paths.keys() - {"fast"}:
                ratios = [p[k] / p["fast"] for p in pairs]
                print(json.dumps(dict(gap=gap, baseline=k, pairs=len(pairs),
                                      median_paired_ratio=median(ratios),
                                      faster=sum(v > 1 for v in ratios))), flush=True)
        for proc in workers.values():
            proc.stdin.close()
        for proc in workers.values():
            if proc.wait():
                raise RuntimeError("V2 worker failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/openformosa-rs")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--gap-ms", type=int, nargs="+", default=[0, 500])
    parser.add_argument("--explicit", action="store_true", help="force the three settings instead of auto")
    parser.add_argument("--generic", action="store_true", help="include generic TensorOps as a third arm")
    args = parser.parse_args()
    if args.rounds < 1 or args.rounds % (6 if args.generic else 2):
        parser.error("rounds must balance the order of every worker")
    if min(args.gap_ms) < 0 or len(set(args.gap_ms)) != len(args.gap_ms):
        parser.error("gaps must be distinct and nonnegative")
    run(args.binary, args.rounds, args.gap_ms, args.explicit, args.generic)
