"""D122. Verify D121 partial histories against D117 and separate timers from dispatch samples."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from .blackbear_profile import check_profile
    from .blackbear_stages import check, read, stage_times
else:
    from blackbear_profile import check_profile
    from blackbear_stages import check, read, stage_times

FORWARD = ("Control", "Int8", "Counters", "Int8Counters")
ORDER = FORWARD + FORWARD[::-1]
MAMBA_ORDER = ("Int8", "Int8Mamba", "Int8Mamba", "Int8")
FINGERPRINT = ("input", "first", "ids", "partial", "committed", "steps", "rows",
               "encoder_tensor", "decoder_tensor")
DISPATCHES = dict(embed=1, rms=66, rotary=44, attention=22, attn_q=22, attn_kv=44, attn_out=22,
                  conv=21, scan=7, mamba_xz=14, mamba_bc=14, mamba_dt=7, mamba_out=7,
                  mlp_gate_up=58, mlp_down=29, residual=58, swiglu=29, last_row=3, lm_head=1)


def check_event(event, reference, index, variant, target):
    check(reference["final"] is False and reference["reused"] == 0 and event["index"] == index
          and event["steps"] > 0 and event["encoder_tensor"] == 45 and event["decoder_tensor"] == 210
          and 1 < event["prefill_rows"] == reference["prefill"]["rows"] <= 256,
          "wrong prefill or TensorOps dispatch")
    for key in FINGERPRINT:
        check(event[key] == reference[key], f"changed {key} at packet {index}")
    tokens = event["steps"] - 1
    check(event["int8_calls"] == (87 * tokens if variant.startswith("Int8") else 0),
          "wrong INT8 replacements")
    check(("profile" in event) == target and ("samples" in event) == target,
          "wrong target coverage")
    if not target:
        return
    check_profile(event)
    calls = event["profile"]["calls"]
    check(event["decoder"]["tensor_dispatches"] == event["decoder_tensor"]
          and calls[0]["rows"] == event["prefill_rows"]
          and all(c["gpu_ms"] > 0 and c["wall_ms"] > 0 for c in calls),
          "invalid decoder profile")
    samples = event["samples"]
    check(len(samples) == (tokens if variant.endswith("Counters") else 0),
          "wrong counter coverage")
    for sample, call in zip(samples, calls[1:]):
        check({k: v["calls"] for k, v in sample["stages"].items()} == DISPATCHES,
              "wrong dispatch mix")
        check(all(math.isclose(sample["command"][k], call[k], abs_tol=1e-6)
                  for k in ("gpu_ms", "wait_ms", "encode_ms")), "wrong command timing")


def summarize(variant, events):
    calls = [c for e in events for c in e["profile"]["calls"][1:]]
    check(calls, "no single-row steps")
    mean = {k: fmean(c[k] for c in calls) for k in ("wall_ms", "encode_ms", "wait_ms", "gpu_ms")}
    result = dict(variant=variant, tokens=len(calls), int8_calls=sum(e["int8_calls"] for e in events),
                  mean_token=mean)
    if variant.endswith("Counters"):
        samples = [s for e in events for s in e["samples"]]
        result["dispatch"] = stage_times(samples)
        result["dispatch"]["by_kernel_ms"] = {
            k: fmean(s["stages"][k]["gpu_ms"] for s in samples) for k in DISPATCHES}
    else:
        # wait_ms runs from commit through completion. Do not sum wait and GPU.
        mean["wait_minus_gpu_ms"] = mean["wait_ms"] - mean["gpu_ms"]
        mean["outside_encode_wait_ms"] = mean["wall_ms"] - mean["encode_ms"] - mean["wait_ms"]
        result["mean_event_ms"] = {k: fmean(e["profile"][k] for e in events)
                                   for k in ("encoder_ms", "first_id_ms", "decoder_ms")}
    return result


def compare_mamba(passes):
    result = {}
    for group, key in (("mean_token", "gpu_ms"), ("mean_event_ms", "decoder_ms")):
        a1, b1, b2, a2 = (row[group][key] for row in passes)
        repeat = abs(a1-a2)
        saved = [a1-b1, a2-b2]
        result[key] = dict(saved_ms=saved, repeat_ms=repeat, passed=min(saved) > repeat)
    result["passed"] = all(v["passed"] for v in result.values())
    return result


def analyze(card, positions, baseline, trace, *, mamba=False):
    control, clips = read(baseline)
    header, rows = read(trace)
    check(header["device"].startswith("metal:") and header["device"] == control["device"]
          and header["revision"] == control["revision"] == card["revision"]
          and header["source"] == card["source"] and header["tensor_ops"] is control["tensor_ops"] is True
          and control["reuse_prefix"] is False and not control.get("tile_prefix", False),
          "wrong backend, model or D117 control")
    pack = header["pack"]
    check(pack["variant"] == "Int8" and pack["group"] == 32
          and pack["extra_bytes"] == 87 * 1536 * 5120 * 36 // 32, "wrong INT8 weights")
    reference = {r["name"]: r["events"] for r in clips}
    check(len(clips) == len(reference) == 30 and set(reference) == set(card["cases"])
          and all(r["ok"] is True for r in clips), "incomplete D117 control")
    check(positions and header["positions"] == positions and positions == sorted(positions),
          "wrong positions")
    targets = {}
    for name, index in positions:
        check(name in reference and type(index) is int and 0 <= index < len(reference[name]) - 1,
              "invalid partial position")
        indices = targets.setdefault(name, set())
        check(index not in indices, "duplicate position")
        indices.add(index)
    n = len(targets)
    order = MAMBA_ORDER if mamba else ORDER
    if mamba:
        check(header["mamba_bytes"] == 21*1536*3072*2 and header["verified"] == 480
              and header["baseline"] == hashlib.sha256(baseline.read_bytes()).hexdigest(),
              "wrong Mamba weights or preflight")
    check(len(rows) == n * len(order), "incomplete replay")
    passes = []
    pooled = {v: [] for v in FORWARD if v.endswith("Counters")}
    for slot, variant in enumerate(order):
        selected = []
        for row, (name, indices) in zip(rows[slot*n:(slot+1)*n], targets.items(), strict=True):
            check((row["slot"], row["variant"], row["name"]) == (slot, variant, name)
                  and len(row["events"]) == max(indices) + 1, "wrong order or incomplete history")
            for i, event in enumerate(row["events"]):
                check_event(event, reference[name][i], i, variant, i in indices)
                if i in indices:
                    selected.append(event)
        passes.append(summarize(variant, selected))
        if variant in pooled:
            pooled[variant].extend(selected)
    # Accumulate dispatch durations across directions before taking shares.
    combined = (compare_mamba(passes) if mamba else
                {v: summarize(v, events)["dispatch"] for v, events in pooled.items()})
    return dict(device=header["device"], revision=header["revision"], clips=n, targets=len(positions),
                events_per_pass=sum(max(indices) + 1 for indices in targets.values()),
                steps_per_pass=sum(e["steps"] for r in rows[:n] for e in r["events"]),
                passes=passes, combined=combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--positions", type=Path, required=True, help="sorted [clip, packet] list")
    parser.add_argument("--mamba", action="store_true", help="D133 FP16 Mamba comparison")
    parser.add_argument("--baseline", type=Path, required=True, help="D117 TensorOps full prefill")
    parser.add_argument("trace", type=Path, help="D122 replay_partials JSONL")
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.reference.read_bytes()), json.loads(args.positions.read_bytes()),
                             args.baseline, args.trace, mamba=args.mamba), indent=2, allow_nan=False))
