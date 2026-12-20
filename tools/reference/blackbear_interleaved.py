"""D132. Verify interleaved BlackBear replays and separate command windows."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median

if __package__:
    from . import blackbear_head_windows as hw, blackbear_profile as bp
    from .blackbear_stages import check, p95, read
else:
    import blackbear_head_windows as hw
    import blackbear_profile as bp
    from blackbear_stages import check, p95, read

PILOT = [("mixed-02", 9), ("mixed-00", 14)]
ORDERS = ("ABBA", "BAAB")
FIELDS = ("input", "first", "ids", "partial", "committed", "steps", "rows", "reused", "decoder_tensor")
PARTS = ("encode", "before_gpu", "gpu", "after_gpu")


def positions(card, reference):
    result = []
    for name in sorted(reference, key=lambda n: (n[-2:], n)):
        count = card["cases"][name]["samples"] * bp.SAMPLE_NS // bp.STEP_NS
        events = reference[name]
        check(len(events) == count + 1 and events[-1]["final"] is True
              and all(e["final"] is False and e["reused"] == 0 and e["decoder_tensor"] == 210
                      and e["encoder_tensor"] == 45 and 1 <= e["steps"] <= 160 for e in events[:-1]),
              "expected complete D117 partial history")
        result.extend((name, i) for i in range(count))
    steps = [reference[name][i]["steps"] for name, i in result]
    check(len(steps) == 210 and sum(steps) == 1592 and steps.count(1) == 32
          and sum(s > 8 for s in steps) == 82 and [reference[n][i]["steps"] for n, i in PILOT] == [17, 15],
          "wrong partial workload")
    return result


def measure(run, expected, variant, due, previous_end):
    sig = run["signature"]
    steps, decoder = expected["steps"], run["decoder"]
    tokens = steps - 1
    attention = tokens if variant in ("B", "H") else 0
    prefetch = tokens if variant in ("B", "P") else 0
    check(run["variant"] == variant and run["due_ns"] == due
          and all(type(run[k]) is int for k in ("due_ns", "start_ns", "end_ns"))
          and run["start_ns"] >= max(due, previous_end) and run["end_ns"] > run["start_ns"],
          "wrong variant or replay clock")
    check(all(sig[k] == expected[k] for k in FIELDS) and sig["reused"] == 0,
          "changed input, scores, choices or caption")
    profile, windows = run["profile"], run["windows"]
    calls = profile["calls"]
    check(len(windows) == len(calls) == steps and profile["encoder_ms"] == 0
          and calls[0]["rows"] == expected["prefill"]["rows"]
          and decoder["tensor_dispatches"] == 210 and decoder["split_attention_calls"] == 0
          and run["int8_calls"] == tokens * 87 and run["token_dispatches"] == tokens * 469
          and run["attention_calls"] == attention * 88 and run["prefetch_calls"] == prefetch * 22
          and run["head_calls"] == run["fused_mlp_calls"] == 0, "changed calls, windows or dispatches")
    bp.check_profile(dict(run, steps=steps, rows=sig["rows"]))
    commands = [hw.parts(call, window) for call, window in zip(calls, windows, strict=True)]
    # Commit and driver scheduling overlap these intervals. Never add them to the total.
    ms = {k: math.fsum(c[k] for c in commands) for k in PARTS}
    ms["other"] = profile["decoder_ms"] - math.fsum(ms.values())
    check(ms["other"] >= -1e-6, "overlapping decoder intervals")
    ms.update(decode=profile["decoder_ms"], prefill_gpu=commands[0]["gpu"],
              token_gpu=math.fsum(c["gpu"] for c in commands[1:]),
              wait_minus_gpu=decoder["wait_ms"]-decoder["gpu_ms"],
              start_lag=(run["start_ns"]-due)/bp.PER_MS)
    return ms


def verify(rows, reference, keys):
    previous_end = 0
    decoded = []
    misses = 0
    check(len(rows) == len(keys)+len(PILOT), "incomplete replay")
    for pos, (row, key) in enumerate(zip(rows, PILOT+keys, strict=True)):
        name, i = key
        check((row["name"], row["index"]) == key and type(row["index"]) is int
              and row["pilot"] is (pos < len(PILOT))
              and len(row["runs"]) == 10, "wrong partial, pilot or repeat count")
        expected = reference[name][i]
        blocks = ORDERS if pos % 2 == 0 else ORDERS[::-1]
        slots = {}
        offset = 0
        for block in ("AA", *blocks):
            slots[block] = []
            for variant in block:
                run = row["runs"][offset]
                due = (10*pos + offset + 1)*bp.STEP_NS
                slots[block].append(measure(run, expected, variant, due, previous_end))
                previous_end = run["end_ns"]
                misses += previous_end > due + bp.STEP_NS
                offset += 1
        decoded.append(dict(name=name, index=i, steps=expected["steps"], slots=slots))
    return decoded[:len(PILOT)], decoded[len(PILOT):], misses

def aggregate(events):
    tokens = sum(e["steps"]-1 for e in events)
    stats = {}
    for block in ("AA", *ORDERS):
        summaries = []
        for slot in range(len(block)):
            samples = [e["slots"][block][slot] for e in events]
            ms = {key: fmean(s[key] for s in samples) for key in samples[0]}
            ms["decode_p95"] = p95([s["decode"] for s in samples])
            ms["gpu_per_token"] = (math.fsum(s["token_gpu"] for s in samples)/tokens
                                   if tokens else None)
            summaries.append(ms)
        stats[block] = summaries
    return stats


def gate(aa, block, values):
    """Require both neighboring pairs to beat both sources of control drift."""
    check(block in ORDERS and len(aa) == 2 and len(values) == 4, "incomplete paired comparison")
    a = [v for label, v in zip(block, values, strict=True) if label == "A"]
    b = [v for label, v in zip(block, values, strict=True) if label == "B"]
    control = abs(aa[0]-aa[1])
    repeat = abs(a[0]-a[1])
    saved = [x-y for x, y in zip(a, b, strict=True)]
    return dict(a=a, b=b, saved_ms=saved, aa_delta_ms=control, repeat_delta_ms=repeat,
                passed=min(saved) > max(control, repeat))


def describe(events):
    stats = aggregate(events)
    aa = [e["slots"]["AA"] for e in events]
    drift = {}
    for k in aa[0][0]:
        ds = [x[k]-y[k] for x, y in aa]
        drift[k] = dict(mean=fmean(ds), mean_abs=fmean(map(abs, ds)), median=median(ds),
                        abs_p95=p95(list(map(abs, ds))), first_slower=sum(d > 0 for d in ds))
    return dict(count=len(events), tokens=sum(e["steps"]-1 for e in events), mean_ms=stats,
                control_delta_ms=drift)


def first_tokens(rows):
    """Exploratory. Count intervening runs on the other setting, within one input."""
    groups = {v: [[], [], []] for v in "AB"}
    for row in rows:
        last = {}
        for i, run in enumerate(row["runs"]):
            if len(run["windows"]) == 1:
                continue
            variant = run["variant"]
            if variant in last:
                gap = i-last[variant]-1
                first = run["windows"][1]
                schedule = (hw.scheduling(first)["scheduling"]
                            if first["scheduling"]["status"] == "measured" else None)
                groups[variant][gap].append((first["gpu_start_ms"], schedule))
            last[variant] = i
    result = {}
    for variant, slots in groups.items():
        result[variant] = []
        for gap, samples in enumerate(slots):
            if not samples:
                continue
            waits, scheduled = zip(*samples, strict=True)
            result[variant].append(dict(intervening=gap, count=len(samples), median_ms=median(waits),
                                        p95_ms=p95(waits), measured=len(samples)-scheduled.count(None),
                                        scheduling_median_ms=None if None in scheduled else median(scheduled)))
    # In either order each eligible input supplies exactly one B at each gap.
    # Compare within input to avoid mistaking longer sequences for longer waits.
    result["b_minus_consecutive"] = []
    for gap in (1, 2):
        deltas = [b[0]-a[0] for a, b in zip(groups["B"][0], groups["B"][gap], strict=True)]
        if deltas:
            result["b_minus_consecutive"].append(dict(intervening=gap, count=len(deltas),
                                                       increases=sum(v > 0 for v in deltas),
                                                       median_ms=median(deltas)))
    return result


def summarize(pilot, events, misses):
    total = describe(events)
    ms = total["mean_ms"]
    gates = {key: {order: gate([v[key] for v in ms["AA"]], order, [v[key] for v in ms[order]])
                   for order in ORDERS} for key in ("decode", "gpu_per_token")}
    groups = {label: describe([e for e in events if low <= e["steps"] <= high])
              for label, low, high in (("one", 1, 1), ("short", 2, 8), ("long", 9, 160))}
    return dict(total=total, groups=groups, pilot=pilot, gates=gates, missed_intervals=misses,
                passed=misses == 0 and all(g["passed"] for m in gates.values() for g in m.values()))


def compare_gaps(rows, reference):
    """Verify both sweeps including the lead, intervening work and last B."""
    jobs = [(gap, name, i, fill) for gap in (1, 2) for name, i in PILOT for fill in "-AHPB"]
    check(len(rows) == 2*len(jobs), "incomplete gap experiment")
    targets = {}
    due = previous_end = 0
    for pos, job in enumerate(jobs + jobs[::-1]):
        gap, name, i, fill = job
        row = rows[pos]
        check((row["gap"], row["name"], row["index"], row["fill"]) == job
              and row["pass"] == pos//len(jobs), "wrong gap schedule")
        sequence = "B" + fill*gap + "B"
        runs = row["runs"]
        check(len(runs) == len(sequence.replace("-", "")), "wrong gap workload")
        pending = iter(runs)
        for v in sequence:
            due += bp.STEP_NS
            if v == "-":
                continue
            run = next(pending)
            measure(run, reference[name][i], v, due, previous_end)
            previous_end = run["end_ns"]
            check(previous_end <= due + bp.STEP_NS, "missed gap interval")
        first = runs[-1]["windows"][1]
        target = dict(before_gpu_ms=first["gpu_start_ms"],
                      scheduling_ms=(hw.scheduling(first)["scheduling"]
                                     if first["scheduling"]["status"] == "measured" else None),
                      spacing_ms=(runs[-1]["start_ns"]-runs[0]["start_ns"])/bp.PER_MS,
                      decode_ms=runs[-1]["profile"]["decoder_ms"])
        targets.setdefault(job, []).append(target)
    result = []
    for job in jobs:
        gap, name, i, fill = job
        control = [e["before_gpu_ms"] for e in targets[gap, name, i, "B"]]
        repeat = abs(control[0]-control[1])
        ds = [e["before_gpu_ms"]-b for e, b in zip(targets[job], control, strict=True)]
        result.append(dict(gap=gap, name=name, index=i, fill=fill, targets=targets[job],
                           added_ms=ds, repeat_delta_ms=repeat, increased=min(ds) > repeat))
    return result


def load(trace, meta):
    header, rows = read(trace)
    check(all(header[k] == v for k, v in meta.items())
          and header["int8_mlp"] is True and header["tensor_ops"] is True
          and header["preflight"] == 210 and header["attention_bytes"] == 297*1024*1024
          and header["interval_ns"] == bp.STEP_NS
          and all(math.isfinite(header[k]) and header[k] >= 0
                  for k in ("verify_ms", "model_ms", "session_ms")), "incorrect D132 setup")
    return header, rows


def analyze(card, baseline, trace, onset=None):
    meta, reference = hw.control(card, baseline)
    header, rows = load(trace, meta)
    pilot, events, misses = verify(rows, reference, positions(card, reference))
    report = dict(setup=header, first_tokens=first_tokens(rows[len(PILOT):]),
                  **summarize(pilot, events, misses))
    if onset is not None:
        info, trials = load(onset, meta)
        report["onset"] = dict(setup=info, comparisons=compare_gaps(trials, reference))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "baseline"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--onset", type=Path, help="additional paired first-token experiment")
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.reference.read_bytes()), args.baseline, args.trace, args.onset),
                     indent=2, allow_nan=False))
