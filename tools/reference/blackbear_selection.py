"""Check D118 host command windows and matched selection trials on mixed-03."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

if __package__:
    from .blackbear_stages import check, read
else:
    from blackbear_stages import check, read

EVENTS = {"partial": (14, 148), "final": (35, 128)}
POLICIES = ("gpu", "ahead", "both")
REVISION = "fb9e3fb4b2fa596eb7222d17755205b800ac83ce"


def command_window(call, window):
    """Return time before and after GPU execution, and the overlapping commit."""
    start, end, returned, submit = (window[key + "_ms"] for key in
                                    ("gpu_start", "gpu_end", "returned", "submit_end"))
    check(0 <= submit <= returned and 0 <= start < end <= returned
          and math.isclose(call["gpu_ms"], end - start, abs_tol=1e-5)
          and abs(call["wait_ms"] - returned) <= 0.05, "command window")
    return start, returned - end, submit


def split(call):
    """Commit and wait overlap the GPU window. Keep both outside the partition."""
    before, after, submit = command_window(call, call["window"])
    parts = {key: call[key + "_ms"] for key in ("encode", "gpu", "read", "finite", "select")}
    parts.update(before_gpu=before, after_gpu=after)
    parts["other"] = call["wall_ms"] - sum(parts.values())
    check(all(math.isfinite(v) and v >= 0 for v in (*parts.values(), call["wait_ms"])),
          "overlapping host times")
    return parts, dict(wall=call["wall_ms"], wait=call["wait_ms"], commit=submit)


def summarize(calls):
    parts, overlapping = zip(*(split(c) for c in calls))
    wall = sum(t["wall"] for t in overlapping)
    tables = {}
    for label, rows in (("partition", parts), ("observed", overlapping)):
        tables[label] = {}
        for key in rows[0]:
            values = sorted(r[key] for r in rows)
            tables[label][key] = dict(median_ms=median(values),
                                      p95_ms=values[math.ceil(.95 * len(values)) - 1],
                                      total_ms=sum(values), percent=sum(values) * 100 / wall)
    return dict(calls=len(calls), **tables)


def host(rows):
    check(len(rows) == 16, "incomplete host trace")
    prefill, tokens = [], []
    for i, row in enumerate(rows):
        turn, slot = divmod(i, 2)
        event = tuple(EVENTS)[slot ^ (turn % 2)]
        steps, length = EVENTS[event]
        calls = row["calls"]
        check((row["round"], row["event"]) == (turn, event)
              and [c["rows"] for c in calls] == [length] + [1] * (steps - 1), "host workload")
        prefill.append(calls[0])
        tokens.extend(calls[1:])
    return dict(prefill=summarize(prefill), token=summarize(tokens))


def compare(groups):
    """Keep the two directions separate, and use wall time as the only gate."""
    def times(runs):
        a, b, c, d = zip(*runs)
        return dict(control_ms=median(a + d), candidate_ms=median(b + c),
                    repeat_delta_ms=median(abs(l - r) for l, r in zip(a, d)),
                    saved_ms=[median(l - r for l, r in zip(a, b)),
                              median(l - r for l, r in zip(d, c))])

    wall = times([[r["wall_ms"] for r in group] for group in groups])
    outside = times([[r["wall_ms"] - r["stats"]["gpu_ms"] for r in group] for group in groups])
    return dict(**wall, passed=min(wall["saved_ms"]) > wall["repeat_delta_ms"],
                outside_gpu=outside)


def screen(rows):
    check(len(rows) == 96, "incomplete selection screen")
    samples = {(name, event): [[] for _ in range(4)] for name in POLICIES for event in EVENTS}
    outputs = {}
    for i, row in enumerate(rows):
        turn, offset = divmod(i, 24)
        group, offset = divmod(offset, 8)
        slot, index = divmod(offset, 2)
        kind = (turn + group) % 3
        event = tuple(EVENTS)[index]
        steps = EVENTS[event][0]
        gpu, ahead = slot in (1, 2) and kind != 1, slot in (1, 2) and kind != 0
        check((row["round"], row["kind"], row["slot"], row["event"], row["steps"])
              == (turn, kind, slot, event, steps)
              and row["policy"] == dict(gpu=gpu, ahead=ahead), "selection schedule")
        stats = row["stats"]
        check((stats["commits"], stats["picks"], stats["prepared"], stats["discarded"])
              == (steps, steps * gpu, steps * ahead, int(ahead)), "wrong submissions")
        check(math.isfinite(row["wall_ms"]) and 0 < stats["gpu_ms"] <= row["wall_ms"]
              and 0 < stats["encode_ms"] <= row["wall_ms"], "invalid timing")
        digests = row["ids"], row["text"]
        check(all(re.fullmatch("[a-f0-9]{64}", v) for v in digests)
              and outputs.setdefault(event, digests) == digests, "changed IDs or text")
        samples[POLICIES[kind], event][turn].append(row)
    result = {}
    for name in POLICIES:
        events = {event: compare(samples[name, event]) for event in EVENTS}
        result[name] = dict(**events, passed=all(v["passed"] for v in events.values()))
    return result


def analyze(path):
    header, rows = read(path)
    check(header["fixture"] == "mixed-03" and header["revision"] == REVISION
          and header["device"].startswith("metal:") and isinstance(header["tensor_ops"], bool)
          and (header["valid"], header["vocab"]) == (114822, 114944) and rows, "wrong fixture")
    if "calls" in rows[0]:
        check(header["tensor_ops"], "expected host trace with TensorOps")
        return dict(**header, host=host(rows))
    return dict(**header, screen=screen(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(p): analyze(p) for p in args.paths}, indent=2, allow_nan=False))
