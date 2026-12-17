"""Compare Flash streaming on MPS and Metal by session and optimization settings."""

import argparse
import json
import math
from contextlib import ExitStack
from statistics import median

if __package__:
    from . import compare_demos as demo
else:
    import compare_demos as demo


def orders(names):
    """Balance positions and ordered neighbours for three or five workers."""
    n = len(names)
    if n not in (3, 5):
        raise ValueError("expected three or five paths")
    offsets = (0, 1, -1, 2, -2)[:n]
    for start in range(n):
        order = [names[(start + offset) % n] for offset in offsets]
        yield order
        yield order[::-1]


def metrics(sample):
    at, ms = sample["at_ms"], sample["ms"]
    if len(at) != 5 or not all(math.isfinite(t) and 0 < t <= ms for t in at):
        raise ValueError("expected five timed events")
    if not math.isfinite(ms) or at != sorted(at):
        raise ValueError("invalid event order or duration")
    out = dict(ms=ms, first_ms=at[0], rest_ms=ms - at[0])
    out.update({f"step_{i}_ms": b - a for i, (a, b) in enumerate(zip(at, at[1:]), 2)})
    if "timing" in sample:
        timing = sample["timing"]
        if len(timing) != len(at):
            raise ValueError("missing Metal timings")
        if not 0 <= sample["setup_ms"] <= at[0]:
            raise ValueError("invalid session setup time")
        for entry in timing:
            for field in ("gpu_ms", "encode_ms", "wait_ms"):
                if not math.isfinite(entry[field]) or entry[field] < 0:
                    raise ValueError(f"invalid {field}")
        first = timing[0]
        out.update(
            setup_ms=sample["setup_ms"],
            first_gpu_ms=first["gpu_ms"],
            first_host_wait_ms=first["wait_ms"] - first["gpu_ms"],
            gpu_ms=sum(t["gpu_ms"] for t in timing),
            encode_ms=sum(t["encode_ms"] for t in timing),
            wait_ms=sum(t["wait_ms"] for t in timing),
            tensor_dispatches=sum(t["tensor_dispatches"] for t in timing),
        )
    return out


def check(name, sample, reference):
    if sample["result"] != reference["result"] or len(sample["result"]) != 5:
        raise ValueError(f"{name} changed a transcript event")
    if name == "mps":
        return
    for key in ("frames", "ctc"):
        if len(sample[key]) != 5 or sample[key] != reference[key]:
            raise ValueError(f"{name} changed {key}")
    if not all(sample["frames"]):
        raise ValueError("empty Flash frame sequence")
    tensor = any(t["tensor_dispatches"] for t in sample["timing"])
    if tensor != name.startswith("tensor"):
        raise ValueError(f"{name} used the wrong Metal path")


def summary(rows):
    result = {}
    for name in rows[0]:
        samples = [row[name] for row in rows]
        result[name] = {k: median(s[k] for s in samples) for k in samples[0]}
        result[name]["p95_ms"] = sorted(s["ms"] for s in samples)[math.ceil(.95 * len(rows)) - 1]
    pairs = [(name, "mps") for name in result if name != "mps"]
    if "reset" in result:
        pairs.append(("reset", "fresh"))
    if "metal" in result:
        pairs.append(("metal", "fresh"))
    if "tensor" in result:
        pairs.append(("tensor", "fresh"))
    if "tensor_reset" in result:
        pairs.extend([("tensor_reset", "reset"), ("tensor_reset", "tensor")])
    if "tensor_auto" in result:
        pairs.extend([("tensor_pool", "tensor"), ("tensor_auto", "tensor_pool"),
                      ("tensor_auto", "fresh")])
    deltas = {}
    for a, b in pairs:
        keys = (result[a].keys() & result[b].keys()) - {"p95_ms", "tensor_dispatches"}
        delta = {k: median(r[a][k] - r[b][k] for r in rows) for k in sorted(keys)}
        delta["faster"] = sum(r[a]["ms"] < r[b]["ms"] for r in rows)
        deltas[f"{a}-{b}"] = delta
    return dict(rounds=len(rows), timings=result, paired=deltas)


def profile(mode, cycles):
    with ExitStack() as stack:
        def start(cmd):
            return stack.enter_context(demo.resident(cmd))

        torch = start(demo.upstream("flash-profile", "mps"))
        metal = start([demo.RUST, "flash-profile", "metal"])
        paths = {"mps": torch, "fresh": lambda: metal("fresh")}
        if mode == "ordinary":
            optimized = start([demo.RUST, "flash-profile-metal", "metal"])
            paths["metal"] = lambda: optimized("fresh")
        elif mode != "optimizations":
            paths["reset"] = lambda: metal("reset")
        if mode in ("tensor", "optimizations"):
            tensor = start([demo.RUST, "flash-profile-tensor", "metal"])
            paths["tensor"] = lambda: tensor("fresh")
            if mode == "optimizations":
                pool = start([demo.RUST, "flash-profile-pool", "metal"])
                auto = start([demo.RUST, "flash-profile-auto", "metal"])
                paths.update(tensor_pool=lambda: pool("fresh"), tensor_auto=lambda: auto("fresh"))
            else:
                paths["tensor_reset"] = lambda: tensor("reset")
        schedule = list(orders(list(paths)))
        reference, rows = None, []
        for i in range(-len(schedule), cycles * len(schedule)):
            samples = {k: paths[k]() for k in schedule[i % len(schedule)]}
            if reference is None:
                reference = samples["fresh"]
            for name, sample in samples.items():
                check(name, sample, reference)
            row = {k: metrics(s) for k, s in samples.items()}
            dispatches = {k: [t["tensor_dispatches"] for t in s["timing"]]
                          for k, s in samples.items() if k != "mps"}
            print(json.dumps({"round": i, "paths": row, "dispatches": dispatches}), flush=True)
            if i >= 0:
                rows.append(row)
        print(json.dumps({"summary": summary(rows)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ordinary-metal", dest="mode", action="store_const", const="ordinary",
                      help="isolate workspace reuse and GPU argmax without TensorOps")
    mode.add_argument("--optimizations", dest="mode", action="store_const", const="optimizations",
                      help="compare regular Metal, TensorOps, pooled buffers and GPU argmax on Metal 4")
    mode.add_argument("--tensor-ops", dest="mode", action="store_const", const="tensor",
                      help="also test Metal 4 TensorOps with fresh and reset sessions")
    parser.add_argument("--cycles", type=int, default=6, help="full measured order cycles")
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("expected a positive cycle count")
    profile(args.mode, args.cycles)
