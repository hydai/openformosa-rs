"""D127: validate paired BlackBear short tails and separate host command encoding."""
import argparse
import json
import math
from pathlib import Path

if __package__:
    from . import blackbear_head_windows as hw
    from . import blackbear_profile as bp
    from .blackbear_stages import check, read
else:
    import blackbear_head_windows as hw
    import blackbear_profile as bp
    from blackbear_stages import check, read

# Samples, decoder steps, last partial and final step counts.
CLIPS = {"mixed-04": (122896, 150, 11, 30), "mixed-03": (133648, 211, 14, 35)}
PACKED = 297 * 1024 * 1024
LAYERS = 29


def split_encode(marks, encode):
    """Boundaries share the origin of the existing per-command encode timer."""
    check(len(marks) == LAYERS + 3 and all(math.isfinite(t) for t in marks)
          and 0 <= marks[0] and all(a <= b for a, b in zip(marks, marks[1:]))
          and marks[-1] <= encode + 1e-9, "missing or invalid layer boundary")
    layers = [marks[i+2] - marks[i+1] for i in range(LAYERS)]
    # A profiled call subtracts consecutive cumulative f64 counters.
    sections = dict(setup=marks[0], input=marks[1]-marks[0], output=marks[-1]-marks[-2],
                    close=max(0., encode-marks[-1]),
                    attention_layers=math.fsum(t for i, t in enumerate(layers) if i % 4 != 3),
                    mamba_layers=math.fsum(layers[3::4]))
    check(math.isclose(math.fsum(sections.values()), encode, abs_tol=1e-9), "encode total changed")
    return dict(sections, **{f"layer_{i}": t for i, t in enumerate(layers)})


def measure(event, expected, index, due, previous_end, variant, detailed):
    # The vocabulary head stays FP32 in all three configurations.
    result = hw.measure(event, expected, index, due, previous_end, "A", capture=detailed)
    calls, marks = event["profile"]["calls"], event["encode_marks_ms"]
    check(event["attention_calls"] == 88 * (len(calls)-1) * (variant == "B")
          and len(marks) == detailed * len(calls), "wrong projection or trace count")
    windows = result.pop("commands")
    commands = []
    for i, call in enumerate(calls):
        encode, gpu, wait, wall = hw.check_call(call)
        item = dict(encode=encode, gpu=gpu, wait_minus_gpu=wait-gpu, wall=wall)
        if detailed:
            item.update(split_encode(marks[i], encode))
            item.update({key: windows[i][key] for key in ("before_gpu", "after_gpu", "other")})
        commands.append(item)
    total = hw.totals(commands)
    result.update(total, prefill_encode=commands[0]["encode"],
                  token_encode=math.fsum(c["encode"] for c in commands[1:]),
                  max_step_encode=max(c["encode"] for c in commands),
                  service_remainder=result["service"] - total["encode"]
                  - total["gpu"] - total["wait_minus_gpu"])
    return result


def run(row, reverse, card, reference):
    names = list(reversed(CLIPS)) if reverse else list(CLIPS)
    check([clip["name"] for clip in row["clips"]] == names, "wrong clip order")
    groups = {}
    for clip in row["clips"]:
        name, events = clip["name"], clip["events"]
        samples, steps, partial, final = CLIPS[name]
        base, case = reference[name], card["cases"][name]
        duration = samples * bp.SAMPLE_NS
        check(case["language"] == "zh" and case["samples"] == samples
              and len(base) == len(events) == duration // bp.STEP_NS + 1
              and sum(e["steps"] for e in base) == steps
              and [e["steps"] for e in base[-2:]] == [partial, final], "wrong clip or workload")
        previous = 0
        for i, event in enumerate(events):
            due = min((i + 1) * bp.STEP_NS, duration)
            check(base[i]["final"] is (i == len(events)-1), "wrong final event")
            result = measure(event, base[i], i, due, previous, row["variant"], row["detailed"])
            previous = event["end_ns"]
            if i >= len(events) - 2:
                group = "final" if base[i]["final"] else "last_partial"
                groups[f"{name}/{group}"] = result
    return groups


def trial(path, reverse, meta, card, reference):
    header, rows = read(path)
    order = hw.ORDERS[reverse]
    check(header == dict(meta, order=order, half_head=False) and len(rows) == 12,
          "wrong experiment or incomplete passes")
    setup, passes = {}, []
    slots = [(i, v) for i, block in enumerate(order) for v in block]
    for j, row in enumerate(rows):
        slot, second = divmod(j, 2)
        load, variant = slots[slot]
        detailed = (slot >= 3) ^ reverse ^ bool(second)
        check((row["slot"], row["load"], row["variant"]) == (slot, load, variant)
              and row["detailed"] is detailed and row["packed_bytes"] == PACKED * (variant != "A"),
              "wrong load, projection or probe order")
        times = {k: row[k + "_ms"] for k in ("verify", "model", "session")}
        check(all(math.isfinite(t) and t > 0 for t in times.values())
              and setup.setdefault(load, times) == times, "inconsistent model load")
        passes.append(dict(variant=variant, load=load, detailed=detailed,
                           ms=run(row, reverse, card, reference)))
    return dict(order=order, setup_ms=list(setup.values()), passes=passes)


def compare(trials, control, candidate):
    """Pair by occurrence within each process. Probe comparisons share the same load."""
    def select(trial, key):
        return [row["ms"] for row in trial["passes"] if (row["variant"], row["detailed"]) == key]

    pairs = [(select(t, control), select(t, candidate)) for t in trials]
    result = {}
    for group, fields in pairs[0][0][0].items():
        result[group] = {}
        for field in fields:
            result[group][field] = hw.contrast([
                ([a[group][field] for a in left], [b[group][field] for b in right])
                for left, right in pairs
            ])
    return result


def analyze(card, baseline, traces):
    meta, reference = hw.control(card, baseline)
    trials = [trial(path, reverse, meta, card, reference)
              for path, reverse in zip(traces, (False, True), strict=True)]
    result = dict(meta, trials=trials)
    for key, detailed in (("plain", False), ("detailed", True)):
        result[key] = {label: compare(trials, (a, detailed), (b, detailed))
                       for label, a, b in (("residency", "A", "C"), ("projection", "C", "B"),
                                           ("combined", "A", "B"))}
    result["probe"] = {v: compare(trials, (v, False), (v, True)) for v in "ACB"}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "baseline"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("traces", type=Path, nargs=2, metavar="TRACE", help="A first, then B first")
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.reference.read_bytes()), args.baseline, args.traces),
                     indent=2, allow_nan=False))
