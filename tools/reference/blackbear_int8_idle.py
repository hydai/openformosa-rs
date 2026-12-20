"""D125. Measure command idle intervals without folding launch delay into the input."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .blackbear_head_windows import contrast, measure
    from .blackbear_profile import PER_MS
    from .blackbear_stages import check, read
else:
    from blackbear_head_windows import contrast, measure
    from blackbear_profile import PER_MS
    from blackbear_stages import check, read

PRIME = "mixed-02"
GAPS = ((0, 0), (0, 640), (160, 640), (320, 640), (480, 640), (640, 640),
        (640, 0), (0, 1280), (1280, 0))
PAIRS = {"lead": ((0, 640), (640, 640)), "spacing": ((0, 640), (0, 1280)),
         "move_wait": ((0, 1280), (1280, 0))}


def packet(event, expected, index, due_ns, previous_end):
    check(expected["final"] is False and expected["prefill"]["rows"] == (32, 40)[index],
          "wrong prefill")
    result = measure(event, expected, index, due_ns, previous_end, "A")
    check(len(event["submit_ms"]) == len(event["windows"]), "missing command offsets")
    last = event["start_ns"] / PER_MS + result["encoder"]
    for stamp, window, call, cmd in zip(event["submit_ms"], event["windows"],
                                        event["profile"]["calls"], result["commands"], strict=True):
        check(math.isfinite(stamp) and stamp >= last + call["encode_ms"] - 1e-5
              and "commit_uptime_s" not in window, "invalid relative command time")
        last = stamp + window["returned_ms"]
        if window["scheduling"]["status"] != "measured":
            for key in ("to_schedule", "scheduling", "after_schedule"):
                cmd[key] = None
    check(last <= event["end_ns"] / PER_MS + 1e-5, "command outside packet")
    return result


def gpu_end(event):
    return event["submit_ms"][-1] + event["windows"][-1]["gpu_end_ms"]


def sample(row, reference):
    lead, spacing = row["gap"]
    prime, first, second = (row[k] for k in ("prime", "first", "second"))
    expected = reference[row["name"]]
    warm = packet(prime, reference[PRIME][0], 0, 0, 0)
    a = packet(first, expected[0], 0, prime["end_ns"] + lead*PER_MS, prime["end_ns"])
    b = packet(second, expected[1], 1, first["start_ns"] + spacing*PER_MS, first["end_ns"])
    check(len(warm["commands"]) == 2 and len(b["commands"]) > 1, "missing INT8 command")
    # An embedding prefill never touches the packed MLP. Count from the last
    # actual INT8 command, even when the first packet emitted multiple tokens.
    prior = prime if len(a["commands"]) == 1 else first
    idle = second["submit_ms"][1] - gpu_end(prior)
    token = b["commands"][1]
    check(idle > 0, "invalid idle interval")
    return dict(lead=(first["start_ns"] - prime["end_ns"]) / PER_MS,
                packet_gap=(second["start_ns"] - first["end_ns"]) / PER_MS,
                spacing=(second["start_ns"] - first["start_ns"]) / PER_MS,
                idle=idle, until_gpu=idle + token["before_gpu"],
                first_prefill_before_gpu=a["commands"][0]["before_gpu"],
                first_prefill_scheduling=a["commands"][0]["scheduling"],
                first_token_before_gpu=None if prior is prime else a["commands"][1]["before_gpu"],
                prefill_before_gpu=b["commands"][0]["before_gpu"],
                prefill_scheduling=b["commands"][0]["scheduling"],
                prefill_gpu=b["commands"][0]["gpu"], encoder=b["encoder"],
                first_service=a["service"], service=b["service"],
                combined_service=a["service"] + b["service"], **token)


def schedule(names, order):
    jobs = [(name, gap) for name in names for gap in GAPS]
    if order == "gap":
        jobs.sort(key=lambda job: GAPS.index(job[1]))
    return jobs


def trial(path, order, meta, names, reference):
    header, rows = read(path)
    setup = {k: header.pop(k + "_ms") for k in ("verify", "model", "session")}
    check(header == dict(meta, order=order) and all(math.isfinite(t) and t > 0 for t in setup.values()),
          "wrong model, control, order or setup")
    jobs = schedule(names, order)
    check(len(rows) == 2*len(jobs), "incomplete grid")
    passes = []
    for turn, layout in enumerate((jobs, jobs[::-1])):
        samples = {}
        for slot, (name, gap) in enumerate(layout):
            row = rows[turn*len(layout)+slot]
            check((row["turn"], row["slot"], row["name"], tuple(row["gap"])) ==
                  (turn, slot, name, gap), "wrong layout")
            samples[name, gap] = sample(row, reference)
        passes.append(samples)
    return setup, passes


def center(values):
    return None if None in values else median(values)


def metric(passes, names, gap, field):
    return [[p[name, gap][field] for name in names] for p in passes]


def compare(passes, names, control, candidate, field):
    a, b = (metric(passes, names, gap, field) for gap in (control, candidate))
    if any(None in group for group in a+b):
        return {"status": "missing"}
    x, y = (list(map(median, groups)) for groups in (a, b))
    result = contrast([(x[i:i+2], y[i:i+2]) for i in (0, 2)])
    deltas = [v-u for xs, ys in zip(a, b, strict=True) for u, v in zip(xs, ys, strict=True)]
    result.update(increases=sum(d > 0 for d in deltas), decreases=sum(d < 0 for d in deltas),
                  ties=deltas.count(0), median_paired_ms=median(deltas))
    return result


def summarize(passes, names):
    cells = []
    for gap in GAPS:
        rows = [p[name, gap] for p in passes for name in names]
        stats = {key: center([r[key] for r in rows]) for key in rows[0]}
        cells.append(dict(gap=gap, count=len(rows), median_ms=stats,
                          scheduling_count=sum(r["scheduling"] is not None for r in rows),
                          pass_medians_ms={k: [center(group) for group in metric(passes, names, gap, k)]
                                           for k in ("idle", "before_gpu", "scheduling")}))
    compared = {tag: {k: compare(passes, names, a, b, k)
                      for k in ("idle", "before_gpu", "scheduling", "after_schedule",
                                "first_prefill_before_gpu", "first_token_before_gpu",
                                "first_prefill_scheduling", "prefill_before_gpu", "prefill_scheduling",
                                "prefill_gpu", "encoder", "first_service", "service", "combined_service")}
                for tag, (a, b) in PAIRS.items()}
    return dict(cells=cells, comparisons=compared)


def analyze(card, positions, baseline, traces):
    header, clips = read(baseline)
    reference = {row["name"]: row["events"] for row in clips}
    check(header["device"].startswith("metal:") and header["revision"] == card["revision"]
          and header["tensor_ops"] is True and header["reuse_prefix"] is False
          and not header.get("tile_prefix", False) and len(reference) == len(clips) == 30
          and set(reference) == set(card["cases"]) and all(r["ok"] is True for r in clips),
          "invalid full-prefill baseline")
    names = sorted({name for name, _ in positions})
    check(len(positions) == 17 and positions == sorted(positions)
          and len({tuple(p) for p in positions}) == 17 and len(names) == 8 and PRIME in names
          and all(name in reference and type(i) is int and 0 <= i < len(reference[name])-1
                  for name, i in positions), "invalid target positions")
    groups = {"prefill_only": [], "with_token": []}
    for name in names:
        groups["prefill_only" if reference[name][0]["steps"] == 1 else "with_token"].append(name)
    check(all(len(group) == 4 for group in groups.values()), "wrong first-packet split")
    meta = dict(device=header["device"], source=card["source"], revision=card["revision"],
                tensor_ops=True, int8_mlp=True, packed_bytes=0, prime=PRIME,
                positions=positions, gaps=list(map(list, GAPS)),
                baseline=hashlib.sha256(baseline.read_bytes()).hexdigest())
    loads, passes = {}, []
    for order, path in zip(("clip", "gap"), traces, strict=True):
        loads[order], pair = trial(path, order, meta, names, reference)
        passes.extend(pair)
    return dict(device=header["device"], revision=card["revision"], setup_ms=loads,
                groups={name: summarize(passes, members) for name, members in groups.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "positions", "baseline"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("traces", type=Path, nargs=2, metavar="TRACE", help="clip first, then gap")
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.reference.read_bytes()), json.loads(args.positions.read_bytes()),
                             args.baseline, args.traces), indent=2, allow_nan=False))
