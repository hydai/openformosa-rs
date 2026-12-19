"""Summarize D115 stage samples, decoder screens or four matched streaming passes."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .blackbear_profile import check_reuse
else:
    from blackbear_profile import check_reuse

GROUPS = {
    "mlp": ("mlp_gate_up", "mlp_down"),
    "attention_projection": ("attn_q", "attn_kv", "attn_out"),
    "mamba_projection": ("mamba_xz", "mamba_bc", "mamba_dt", "mamba_out"),
    "lm_head": ("lm_head",),
    "attention": ("attention", "rotary"),
    "mamba": ("conv", "scan"),
    "other": ("rms", "embed", "residual", "swiglu", "last_row"),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.loads(next(stream)), [json.loads(line) for line in stream]


def stage_times(samples):
    times = Counter()
    names = {name for parts in GROUPS.values() for name in parts}
    for sample in samples:
        stages = sample["stages"]
        check(set(stages) == names and sum(v["calls"] for v in stages.values()) == 469
              and all(v["calls"] > 0 and math.isfinite(v["gpu_ms"]) and v["gpu_ms"] > 0
                      for v in stages.values()), "incomplete token")
        for group, parts in GROUPS.items():
            times[group] += sum(stages[k]["gpu_ms"] for k in parts)
    total = sum(times.values())
    check(total > 0 and all(math.isfinite(v) and v > 0 for v in times.values()), "bad counters")
    return {"tokens": len(samples), "mean_stage_sum_ms": total / len(samples),
            "mean_ms": {k: t / len(samples) for k, t in times.items()},
            "share_percent": {k: 100 * t / total for k, t in times.items()}}


def savings(rounds):
    controls = [(r[0] + r[-1]) / 2 for r in rounds]
    noise = median(abs(r[0] - r[-1]) for r in rounds)
    return {"baseline_ms": median(controls), "repeat_delta_ms": noise,
            "saved_ms": [median(base - r[i] for r, base in zip(rounds, controls))
                         for i in range(1, len(rounds[0]) - 1)]}


def probe(path):
    header, rows = read(path)
    check(header["tensor_ops"] and len(rows) in (16, 80), "truncated probe")
    sampled = len(rows) == 16
    variants = ["Control", "Counters"] if sampled else [
        "Control", "One", "Two", "Four", "Control"]
    if not sampled and rows[2]["variant"] == "Ahead4":
        variants = ["Control", "Ahead4", "Ahead8", "Ahead16", "Control"]
    n = len(variants)
    output = {"order": variants, "device": header["device"], "revision": header["revision"]}
    all_samples, all_controls = [], []
    for index, (event, steps) in enumerate((("partial", 14), ("final", 35))):
        trials = rows[index::2]
        samples, controls = [], []
        for i, trial in enumerate(trials):
            turn, slot = divmod(i, n)
            mode = variants[slot if turn % 2 == 0 else -1 - slot]
            # Initial counters were collected before the optional slot was logged.
            check((trial["round"], trial.get("slot", slot), trial["event"], trial["steps"],
                   trial["variant"]) == (turn, slot, event, steps, mode), "wrong schedule or steps")
            check(all(trial[k] == trials[0][k] for k in ("text", "ids")), "decoder mismatch")
            calls = trial["profile"]["calls"]
            elapsed = trial["profile"]["decoder_ms"]
            check(len(calls) == steps and 1 < calls[0]["rows"] <= 256
                  and all(c["rows"] == 1 for c in calls[1:])
                  and math.isfinite(elapsed) and elapsed > 0
                  and all(math.isfinite(c["gpu_ms"]) and c["gpu_ms"] > 0 for c in calls)
                  and len(trial["samples"]) == (steps - 1 if mode == "Counters" else 0),
                  "malformed stage sample")
            samples.extend(trial["samples"])
            if mode == "Control":
                controls.extend(c["gpu_ms"] for c in trial["profile"]["calls"][1:])
        if sampled:
            all_samples.extend(samples)
            all_controls.extend(controls)
            output[event] = stage_times(samples)
            output[event]["control_gpu_median_ms"] = median(controls)
            output[event]["sampled_gpu_median_ms"] = median(x["command"]["gpu_ms"] for x in samples)
            continue
        output[event] = {}
        for direction, name in enumerate(("forward", "reverse")):
            groups = [trials[j:j+n] for j in range(direction*n, len(trials), 2*n)]
            if direction:
                groups = [list(reversed(g)) for g in groups]
            output[event][name] = {
                "decoder": savings([[t["profile"]["decoder_ms"] for t in g] for g in groups]),
                "token_gpu": savings([[sum(c["gpu_ms"] for c in t["profile"]["calls"][1:])
                                       for t in g] for g in groups])}
    if sampled:
        output["combined"] = stage_times(all_samples)
        output["combined"]["control_gpu_median_ms"] = median(all_controls)
        output["combined"]["sampled_gpu_median_ms"] = median(
            x["command"]["gpu_ms"] for x in all_samples)
    return output


def p95(values):
    return sorted(values)[math.ceil(len(values)*0.95)-1]


def captions(rows):
    # D114 paced runs are interleaved. Compare the event sequence within each
    # clip independently of order, timing and TensorOps settings.
    return {row["name"]: [tuple(e[k] for k in ("steps", "rows", "partial", "committed"))
                          for e in row["events"]] for row in rows}


def sweep(paths, baseline=None, *, int8_mlp=False, reuse_prefix=False):
    check(not (int8_mlp and reuse_prefix), "select one optimization")
    option = "reuse_prefix" if reuse_prefix else "int8_mlp" if int8_mlp else "prefetch_kv"
    check(len(paths) == 4, "need baseline, candidate, candidate, baseline")
    if baseline:
        original, paced = read(baseline)
        check(original["trial"] == "Paced" and not original.get("prefetch_kv", False)
              and not original.get("int8_mlp", False)
              and not original.get("reuse_prefix", False)
              and len(paced) == 120 and all(r["ok"] for r in paced), "invalid paced baseline")
        expected = captions(paced[:30])
        check(len(expected) == 30 and all(captions(paced[i:i+30]) == expected
                                         for i in range(30, 120, 30)), "unstable paced baseline")
    signatures, results, runs = [], [], []
    settings = None
    for path, enabled in zip(paths, (False, True, True, False)):
        header, rows = read(path)
        current = tuple(header[k] for k in ("device", "tensor_ops", "reference", "revision"))
        check((settings is None or current == settings) and header["trial"] == "Sweep"
              and header["prefetch_kv"] is (enabled and option == "prefetch_kv")
              and header.get("int8_mlp", False) is (enabled and int8_mlp)
              and header.get("reuse_prefix", False) is (enabled and reuse_prefix)
              and not header["profile"], "wrong run")
        settings = current
        check(len(rows) == len({row["name"] for row in rows}) == 30, "incomplete speech set")
        if baseline:
            check(all(original[k] == header[k] for k in ("reference", "revision"))
                  and captions(rows) == expected, "different paced output or work")
        work, clips, partials, finals = [], [], [], []
        initial_ms = 0
        calls = steps = reused_rows = previous_end = 0
        prefill_only = []
        for slot, row in enumerate(rows):
            check(row["mode"] == "Incremental" and row["ok"] is True and row["slot"] == slot,
                  "wrong order or final")
            clip = []
            check_reuse(row["events"], enabled and reuse_prefix)
            for event in row["events"]:
                check(event["due_ns"] is None and "profile" not in event, "unexpected pacing")
                check(previous_end <= event["start_ns"] < event["end_ns"], "invalid event clock")
                previous_end = event["end_ns"]
                check(event["steps"] > 0 and event["rows"] > 0, "empty decode")
                tokens = event["steps"] - 1
                check(event["prefetch_calls"] == tokens * 22 * header["prefetch_kv"],
                      "wrong prefetch count")
                check(event.get("int8_mlp_calls", 0) == tokens * 87 * header.get("int8_mlp", False),
                      "wrong INT8 MLP count")
                check(all((event[k]["tensor_dispatches"] > 0) == header["tensor_ops"]
                          for k in ("encoder", "decoder"))
                      and event["decoder"]["split_attention_calls"] == 0, "wrong backend")
                steps += event["steps"]
                calls += event["int8_mlp_calls" if int8_mlp else "prefetch_calls"]
                reused_rows += event.get("reused_rows", 0)
                work.append((row["name"], *(event[k] for k in ("steps", "rows", "partial", "committed")),
                             event["encoder"]["tensor_dispatches"], event["decoder"]["tensor_dispatches"]))
                clip.append((event["end_ns"] - event["start_ns"]) / 1e6)
                if tokens == 0:
                    prefill_only.append(clip[-1])
            check(clip, "missing final")
            partials.extend(clip[:-1])
            if len(clip) > 1:
                initial_ms += clip[0]
            finals.append(clip[-1])
            clips.append(sum(clip))
        check(len(work) == 240 and (not signatures or signatures == work), "different work")
        signatures = work
        runs.append(clips)
        results.append({
            "setup_ms": sum(header[k] for k in ("verify_ms", "model_ms", "sessions_ms")),
            "total_ms": sum(clips), "steps": steps, "calls": calls, "reused_rows": reused_rows,
            "prefill_only_events": len(prefill_only), "prefill_only_ms": sum(prefill_only),
            "partial_p95_ms": p95(partials), "final_p95_ms": p95(finals),
            "first_partial_ms": initial_ms, "later_partials_ms": sum(partials) - initial_ms,
            "final_total_ms": sum(finals),
            "peak_mib": max(r["memory"]["peak_bytes"] for r in rows) / 2**20,
            "gpu_ms": {k: sum(e[k]["gpu_ms"] for row in rows for e in row["events"])
                       for k in ("encoder", "decoder")},
        })
    delta = abs(sum(runs[0]) - sum(runs[3]))
    pairs = []
    for a, b in ((0, 1), (3, 2)):
        base, candidate = runs[a], runs[b]
        saved = sum(base) - sum(candidate)
        pairs.append(dict(saved_ms=saved, percent=100 * saved / sum(base),
                          wins=sum(x > y for x, y in zip(base, candidate)), passed=saved > delta))
    slower = [row["name"] for row, (a1, b1, b2, a2) in zip(rows, zip(*runs))
              if b1 > a1 and b2 > a2]
    # The D114 corpus uses <group>-<index>. These are descriptive splits,
    # since both clip duration and the number of generated tokens vary.
    groups = {}
    for row, (a1, b1, b2, a2) in zip(rows, zip(*runs)):
        name = row["name"].rpartition("-")[0] or "other"
        group = groups.setdefault(name, Counter())
        group.update(clips=1, events=len(row["events"]),
                     single_tokens=sum(e["steps"] - 1 for e in row["events"]),
                     forward_base_ms=a1, reverse_base_ms=a2,
                     forward_saved_ms=a1-b1, reverse_saved_ms=a2-b2)
    for group in groups.values():
        for direction in ("forward", "reverse"):
            group[f"{direction}_percent"] = (100 * group[f"{direction}_saved_ms"]
                                            / group[f"{direction}_base_ms"])
    return dict(device=header["device"], tensor_ops=header["tensor_ops"], runs=results,
                candidate=option,
                repeat_delta_ms=delta, pairs=pairs, slower_in_both=slower, groups=groups,
                checked_paced=baseline is not None, passed=all(pair["passed"] for pair in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="one probe or four sweep logs in ABBA order")
    parser.add_argument("--baseline", type=Path, help="also compare work against D114 paced run")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--int8-mlp", action="store_true", help="check D116 INT8")
    options.add_argument("--reuse-prefix", action="store_true", help="check D117 incremental prefix reuse")
    args = parser.parse_args()
    if len(args.logs) == 1 and not args.baseline and not (args.int8_mlp or args.reuse_prefix):
        report = probe(args.logs[0])
    elif len(args.logs) == 4:
        report = sweep(args.logs, args.baseline, int8_mlp=args.int8_mlp, reuse_prefix=args.reuse_prefix)
    else:
        parser.error("provide one probe or four sweep logs (optional --baseline)")
    print(json.dumps(report, indent=2, allow_nan=False))
