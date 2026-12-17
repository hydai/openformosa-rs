"""Interleave warm, batch-one requests for the six README examples on one Mac."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("barbet", "flash", "blackbear", "sikadeer", "v1", "v2", "v1-capped", "v2-fixed")
PY = ".local/Barbet/.venv/bin/python"
RUST = str(Path(os.environ.get("CARGO_TARGET_DIR") or "target") / "release/examples/readme_bench")
EXTRAS = {
    "sikadeer": [
        "opencv-python-headless==5.1.0.95",
        "rapidfuzz==3.14.7",
        "jsonschema==4.26.0",
        "transformers==4.57.6",
    ],
    "v1": ["einops==0.8.1", "numpy==2.3.5", "librosa==0.11.0", "transformers==4.57.6"],
}


def python_command(model):
    family = model.split("-")[0]
    cmd = [".local/magpie-env/bin/python" if family == "v2" else PY]
    if family in EXTRAS:
        cmd = ["uv", "run", "--offline", "--no-project", "--python", PY]
        for dep in EXTRAS[family]:
            cmd.extend(["--with", dep])
        cmd.append("python")
    return [*cmd, "-B"]


def upstream(model, device):
    return [*python_command(model), "tools/reference/readme_torch.py", model, device]


@contextmanager
def resident(cmd):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
        RAYON_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
    )
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT, env=env
    ) as proc:
        for line in proc.stdout:
            if line.strip() == "ready":
                break
            print(line, file=sys.stderr, end="")
        else:
            raise RuntimeError(f"failed to load {cmd[-2:]}")

        def request(command=""):
            proc.stdin.write(command + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"failed request for {cmd[-2:]}")
            return json.loads(line)

        yield request
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"worker failed for {cmd[-2:]}")


def summarize(rows):
    """Use the ratio of medians only for equal outputs or equal synthesis work."""
    if not rows or len(rows) % 2 or any(r["round"] != i for i, r in enumerate(rows)):
        raise ValueError("expected complete pairs in alternating order")

    def times(side):
        values = [r[side]["ms"] for r in rows]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError("expected finite positive timings")
        return values

    upstream_ms, native_ms = times("torch"), times("rust")
    a, b = statistics.median(upstream_ms), statistics.median(native_ms)
    same = all(
        r[side]["result"] == rows[0]["torch"]["result"]
        for r in rows for side in ("torch", "rust")
    )
    wins = sum(x > y for x, y in zip(upstream_ms, native_ms))
    return dict(
        torch_ms=a, rust_ms=b, matched=same, ratio=a / b if same else None,
        torch_range=[min(upstream_ms), max(upstream_ms)],
        rust_range=[min(native_ms), max(native_ms)],
        rounds=len(rows), rust_faster_pairs=wins if same else None,
    )


TTS = ("v1", "v2", "v1-capped", "v2-fixed")


def bench(model, backend, warmup, rounds, tiled=False, auto=False, mps_rng=False):
    if mps_rng and (not auto or model not in ("v1", "v2")):
        raise ValueError("MPS noise comparison requires natural V1/V2 with tts-auto")
    if auto and (model not in TTS or backend != "gpu" or tiled):
        raise ValueError("tts-auto requires a GPU speech workload without manual overrides")
    if tiled and (model, backend) != ("v2-fixed", "gpu"):
        raise ValueError("16x32 with overlap requires v2-fixed on GPU")
    variant = ["tts-auto"] if auto else ["tensor-16x32-overlap"] if tiled else []
    if mps_rng:
        variant = ["tts-auto-mps"]
    fields = {"variant": variant[0]} if variant else {}
    gpu = backend == "gpu"
    with ExitStack() as stack:
        reference = upstream(model, "mps" if gpu else "cpu")
        if mps_rng:
            reference.append("tts-auto-mps")
        py = stack.enter_context(resident(reference))
        rs = stack.enter_context(resident([RUST, model, "metal" if gpu else "cpu", *variant]))
        rows = []
        for i in range(-warmup, rounds):
            result = {"model": model, "backend": backend, "round": i, **fields}
            order = [("torch", py), ("rust", rs)]
            for name, run in (order if i % 2 == 0 else reversed(order)):
                result[name] = run()
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if i >= 0:
                rows.append(result)
        summary = dict(model=model, backend=backend, summary=summarize(rows), **fields)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--backends", nargs="+", choices=("cpu", "gpu"), default=["cpu", "gpu"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--tensor-16x32-overlap", action="store_true",
                        help="test V2 TensorOps, 16x32 flow tiles and concurrent CPU voice sampling")
    parser.add_argument("--tts-auto", action="store_true",
                        help="test automatic V1/V2 GPU settings and require the measured TensorOps route")
    parser.add_argument("--tts-mps-rng", action="store_true",
                        help="match the pinned MPS normal draws for natural --tts-auto requests")
    args = parser.parse_args()
    if args.tts_mps_rng and (not args.tts_auto or not set(args.models) <= {"v1", "v2"}):
        parser.error("--tts-mps-rng requires --tts-auto and natural --models v1 and/or v2")
    if args.tts_auto and (args.tensor_16x32_overlap or args.backends != ["gpu"]
                          or not set(args.models) <= set(TTS)):
        parser.error("--tts-auto requires --backends gpu and only V1/V2 models without overrides")
    if args.tensor_16x32_overlap and (args.models != ["v2-fixed"] or args.backends != ["gpu"]):
        parser.error("--tensor-16x32-overlap requires --models v2-fixed --backends gpu")
    if args.warmup < 1 or args.rounds < 2 or args.rounds % 2:
        parser.error("warm up at least once and use a positive even number of rounds")
    for model in args.models:
        for backend in args.backends:
            bench(model, backend, args.warmup, args.rounds, args.tensor_16x32_overlap,
                  args.tts_auto, args.tts_mps_rng)
