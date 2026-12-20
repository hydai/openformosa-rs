"""D124: separate matrix residency from FP16 dispatch on matched BlackBear updates."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median

if __package__:
    from . import blackbear_profile as bp
    from .blackbear_selection import command_window
    from .blackbear_stages import check, p95, read
else:
    import blackbear_profile as bp
    from blackbear_selection import command_window
    from blackbear_stages import check, p95, read

ORDERS = (["A", "CBBC", "A"], ["BC", "AA", "CB"])
TAIL = "mixed-04"
PACKED = 2 * 114944 * 1536
SIGNATURE = ("input", "first", "ids", "partial", "committed", "steps", "rows", "final",
             "encoder_tensor", "decoder_tensor", "reused")


def scheduling(window):
    """Partition only the pre-GPU interval. Scheduling can overlap GPU execution."""
    start = window["gpu_start_ms"]
    sample = window["scheduling"]
    if sample["status"] in ("unavailable", "invalid"):
        return dict(to_schedule=0., scheduling=0., after_schedule=0., unclassified=start)
    check(sample["status"] == "measured"
          and 0 <= sample["start_ms"] <= sample["end_ms"] <= window["returned_ms"],
          "invalid scheduling interval")
    first, last = (min(start, sample[k]) for k in ("start_ms", "end_ms"))
    return dict(to_schedule=first, scheduling=last-first, after_schedule=start-last, unclassified=0.)


def check_call(call):
    encode, gpu, wait, wall = (call[k + "_ms"] for k in ("encode", "gpu", "wait", "wall"))
    check(0 < gpu <= wait <= wall - encode + 1e-6 and encode >= 0 and math.isfinite(wall),
          "invalid call timing")
    return encode, gpu, wait, wall


def parts(call, window):
    before, after, commit = command_window(call, window)
    encode, gpu, wait, wall = check_call(call)
    # Wall and wait use Instant. GPU and submission boundaries use Mach uptime.
    # Both clock reads and score copies are included in the remainder.
    other = wall - encode - before - gpu - after
    check(other >= -1e-6, "commands exceed call duration")
    return dict(encode=encode, before_gpu=before, gpu=gpu, after_gpu=after, other=other,
                wall=wall, commit=commit, commit_overlap=max(0, min(commit - before, gpu)),
                host_command=encode + wait - gpu, **scheduling(window))


def measure(event, expected, index, due, previous_end, variant, *, capture=True):
    sig = event["signature"]
    check(event["index"] == index and event["due_ns"] == due, "incorrect audio clock")
    delay = bp.delays(event, previous_end, previous_end)
    check(all(sig[k] == expected[k] for k in SIGNATURE)
          and sig["reused"] == 0 and sig["encoder_tensor"] == 45 and sig["decoder_tensor"] == 210,
          "changed input, choices, work or captions")
    tokens = sig["steps"] - 1
    calls = event["profile"]["calls"]
    check(event["int8_calls"] == 87 * tokens and event["head_calls"] == tokens * (variant == "B")
          and event["decoder"]["tensor_dispatches"] == 210
          and event["decoder"]["split_attention_calls"] == 0
          and len(calls) == tokens + 1 > 0 and len(event["windows"]) == len(calls) * capture
          and calls[0]["rows"] == expected["prefill"]["rows"], "wrong dispatches or windows")
    bp.check_profile({**event, "steps": sig["steps"], "rows": sig["rows"]})
    commands = [parts(c, w) for c, w in zip(calls, event["windows"], strict=True)] if capture else []
    return dict(delivery=delay["delivery"] / bp.PER_MS, busy=delay["busy"] / bp.PER_MS,
                wake=(delay["wait"] - delay["busy"]) / bp.PER_MS,
                service=delay["service"] / bp.PER_MS, encoder=event["profile"]["encoder_ms"],
                commands=commands)


def totals(calls):
    return {k: math.fsum(c[k] for c in calls) for k in calls[0]}


def summarize(slow, tail):
    calls = [c for e in slow for c in e["commands"][1:]]
    check(len(slow) == 17 and len(calls) == 303 and [len(e["commands"]) for e in tail] == [11, 30],
          "incomplete target workload")
    means = {k: v / len(calls) for k, v in totals(calls).items()}
    per_event = {}
    for label, event in zip(("last_partial", "final"), tail, strict=True):
        times = totals(event["commands"])
        per_event[label] = {**times, "prefill_gpu": event["commands"][0]["gpu"],
                            **{k: event[k] for k in ("delivery", "busy", "wake", "service", "encoder")}}
    return dict(token=means, token_p95={k: p95([c[k] for c in calls]) for k in means},
                prefill={k: fmean(e["commands"][0][k] for e in slow) for k in means},
                **per_event)


def run(row, targets, card, reference):
    check([clip["name"] for clip in row["clips"]] == list(targets), "missing or reordered recording")
    slow, tail = [], []
    history = steps = 0
    for clip in row["clips"]:
        name, events = clip["name"], clip["events"]
        base, indices = reference[name], targets[name]
        duration = card["cases"][name]["samples"] * bp.SAMPLE_NS
        size = len(base) if name == TAIL else max(indices) + 1
        check(len(base) == duration // bp.STEP_NS + 1 and len(events) == size, "incomplete history")
        if name == TAIL:
            check(duration == 12 * bp.STEP_NS + bp.PER_MS, "expected 1 ms tail")
        previous_end = 0
        for i, event in enumerate(events):
            due = min((i + 1) * bp.STEP_NS, duration)
            result = measure(event, base[i], i, due, previous_end, row["variant"])
            previous_end = event["end_ns"]
            history += 1
            steps += len(result["commands"])
            if i in indices:
                slow.append(result)
            if name == TAIL and i >= size - 2:
                tail.append(result)
    check((history, steps) == (78, 881), "different replay coverage")
    return summarize(slow, tail)


def first_tokens(rows):
    """Exploratory only. Keep clip starts apart from actual preceding packets."""
    groups = {"clip_start": [], "after_prefill_only": [], "after_token": []}
    for row in rows:
        for clip in row["clips"]:
            previous = None
            for event in clip["events"]:
                if event["signature"]["final"]:
                    # The 1 ms final is a different cadence and prompt.
                    continue
                windows = event["windows"]
                if len(windows) > 1:
                    group = ("clip_start" if previous is None else
                             "after_prefill_only" if previous == 1 else "after_token")
                    groups[group].append(windows[1])
                previous = len(windows)
    result = {}
    for key, group in groups.items():
        waits = [w["gpu_start_ms"] for w in group]
        measured = [scheduling(w)["scheduling"] for w in group
                    if w["scheduling"]["status"] == "measured"]
        result[key] = dict(calls=len(group), measured=len(measured),
                           min_ms=min(waits, default=None), max_ms=max(waits, default=None),
                           median_ms=median(waits) if waits else None,
                           median_scheduling_ms=median(measured) if measured else None)
    return result


def trial(path, order, meta, targets, card, reference):
    header, rows = read(path)
    check(header == dict(meta, order=order) and len(rows) == 6, "wrong trial or incomplete passes")
    setup = {}
    passes = []
    layout = [(load, v) for load, block in enumerate(order) for v in block]
    for slot, (row, (load, variant)) in enumerate(zip(rows, layout, strict=True)):
        check((row["slot"], row["load"], row["variant"]) == (slot, load, variant)
              and row["packed_bytes"] == PACKED * (variant != "A"), "wrong resident matrix or order")
        times = {k: row[k + "_ms"] for k in ("verify", "model", "session")}
        check(all(math.isfinite(t) and t > 0 for t in times.values())
              and setup.setdefault(load, times) == times, "inconsistent model load")
        passes.append(dict(variant=variant, load=load, ms=run(row, targets, card, reference)))
    return dict(order=order, setup_ms=list(setup.values()), passes=passes,
                first_token=first_tokens(rows))


def contrast(pairs):
    """A change is stable only if both directions exceed control drift in both trials."""
    check(len(pairs) == 2 and all(len(x) == len(y) == 2 for x, y in pairs), "incomplete comparison")
    changes, drift = [], []
    for control, candidate in pairs:
        drift.append(abs(control[0] - control[1]))
        changes.append([y - x for x, y in zip(control, candidate, strict=True)])
    status = "inconclusive"
    if all(min(delta) > noise for delta, noise in zip(changes, drift)):
        status = "higher"
    if all(max(delta) < -noise for delta, noise in zip(changes, drift)):
        status = "lower"
    return dict(candidate_minus_control_ms=changes, repeat_ms=drift, status=status)


def compare(trials, control, candidate):
    def values(group, field, variant, t):
        return [row["ms"][group][field] for row in t["passes"] if row["variant"] == variant]

    result = {}
    for group, fields in trials[0]["passes"][0]["ms"].items():
        result[group] = {}
        for field in fields:
            result[group][field] = contrast([
                (values(group, field, control, t), values(group, field, candidate, t))
                for t in trials
            ])
    return result


def control(card, baseline):
    header, clips = read(baseline)
    reference = {row["name"]: row["events"] for row in clips}
    check(header["device"].startswith("metal:") and header["revision"] == card["revision"]
          and header["tensor_ops"] is True and header["reuse_prefix"] is False
          and not header.get("tile_prefix", False)
          and len(clips) == len(reference) == 30 and set(reference) == set(card["cases"])
          and all(row["ok"] is True for row in clips), "invalid D117 control")
    meta = dict(device=header["device"], source=card["source"], revision=card["revision"],
                tensor_ops=True, int8_mlp=True, baseline=hashlib.sha256(baseline.read_bytes()).hexdigest())
    return meta, reference


def analyze(card, positions, baseline, traces):
    meta, reference = control(card, baseline)
    check(len(positions) == 17 and positions == sorted(positions), "wrong positions")
    targets = {}
    for name, i in positions:
        check(name in reference and type(i) is int and 0 <= i < len(reference[name])-1
              and i not in targets.setdefault(name, set()), "invalid partial position")
        targets[name].add(i)
    check(len(targets) == 8 and TAIL in targets and max(targets[TAIL]) < 11, "wrong tail")
    meta["positions"] = positions
    trials = [trial(path, order, meta, targets, card, reference)
              for path, order in zip(traces, ORDERS, strict=True)]
    return dict(device=meta["device"], revision=card["revision"], trials=trials,
                residency=compare(trials, "A", "C"), projection=compare(trials, "C", "B"),
                combined=compare(trials, "A", "B"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "positions", "baseline"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("traces", type=Path, nargs=2, metavar="TRACE", help="A first, then B first")
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.reference.read_bytes()), json.loads(args.positions.read_bytes()),
                             args.baseline, args.traces), indent=2, allow_nan=False))
