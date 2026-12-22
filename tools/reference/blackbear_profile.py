"""Validate BlackBear paced/paired logs and print aggregates only. No model required."""

import argparse
import hashlib
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from statistics import median

STEP_NS = 640_000_000
SAMPLE_NS = 62_500
PER_MS = 1_000_000
PAIRS = ("Continuous", "Isolated", "Isolated", "Continuous")
STREAM_PROMPT_ROWS = 18  # D114 pinned tokenizer and incremental instruction


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_reuse(events, enabled, tile_prefix=False):
    """D114 clips all fit the prefix path. The last event always starts fresh."""
    previous = 0
    for index, event in enumerate(events):
        final = index == len(events) - 1
        keep = enabled and not final
        if tile_prefix or "full_rows" in event or "checkpointed" in event:
            rows = event.get("full_rows", 0)
            require(isinstance(rows, int) and event["rows"] < rows <= 256, "invalid full prefill")
            keep = keep and (not tile_prefix or rows >= 64)
            require(event.get("checkpointed") is keep, "wrong checkpoint decision")
        expected = previous if keep else 0
        require(event.get("reused_rows", 0) == expected, "unexpected reused rows")
        previous = STREAM_PROMPT_ROWS + event["rows"] if keep else 0


def check_profile(event):
    profile = event["profile"]
    calls = profile["calls"]
    require(len(calls) == event["steps"] and calls, "wrong decoder call count")
    require(calls[0]["rows"] > 0 and calls[0]["rows"] + event.get("reused_rows", 0) > event["rows"] and
            all(call["rows"] == 1 for call in calls[1:]), "wrong prefill/token shape")
    for field in ("gpu_ms", "encode_ms", "wait_ms", "wall_ms"):
        values = [call[field] for call in calls]
        require(all(math.isfinite(t) and t >= 0 for t in values), "invalid decoder time")
        if field != "wall_ms":
            require(math.isclose(sum(values), event["decoder"][field], abs_tol=1e-6),
                    "decoder counters do not add up")
    service = (event["end_ns"] - event["start_ns"]) / PER_MS
    require(0 <= profile["encoder_ms"] <= service and
            sum(c["wall_ms"] for c in calls) <= profile["decoder_ms"] + 1e-6 and
            calls[0]["wall_ms"] <= profile["first_id_ms"] <= profile["decoder_ms"] and
            profile["encoder_ms"] + profile["decoder_ms"] <= service + 1e-6,
            "inconsistent host intervals")


def delays(event, previous_end, isolated_end):
    """Replay measured service and wake-up overhead, clearing only inter-clip carry."""
    due, start, end = (event[k] for k in ("due_ns", "start_ns", "end_ns"))
    require(0 <= due <= start <= end and previous_end <= start, "invalid event clock")
    service = end - start
    busy = max(0, previous_end - due)
    residual = start - due - busy
    return {
        "service": service,
        "wait": start - due,
        "busy": busy,
        "delivery": end - due,
        "isolated": max(0, isolated_end - due) + residual + service,
    }


def check_run(header, rows, card, signatures):
    """Cross-check order, actual audio clock, output and work against every prior pass."""
    offset = header.get("clip_offset", 0)
    if "clip_offset" in header:
        require(type(offset) is int and 0 <= offset < 30 and header["trial"] == "PacedOnce"
                and header["tensor_ops"] is True and header.get("int8_mlp") is True
                and not any(header.get(k) for k in ("profile", "half_head", "fused_mlp", "reuse_prefix")),
                "invalid clip offset trial")
    paired = header["trial"] == "Paired"
    tile_prefix = header.get("tile_prefix", False)
    require(tile_prefix is False or (tile_prefix is True and header["trial"] == "PacedOnce"
            and header["tensor_ops"] is True and header.get("reuse_prefix") is True
            and not any(header.get(k) for k in ("profile", "prefetch_kv", "int8_mlp"))),
            "invalid tile trial")
    half_head = header.get("half_head", False)
    half_attention = header.get("half_attention", False)
    fused_mlp = header.get("fused_mlp", False)
    int8_prefetch = header.get("int8_mlp", False) and header.get("prefetch_kv", False)
    # D130 explicitly records the combination. Do not accept a mixed D126/D129 log.
    combined = header.get("attention_prefetch", False)
    require(combined is (int8_prefetch is True and half_attention is True),
            "invalid INT8 prefetch combination")
    if int8_prefetch:
        require(header["int8_mlp"] is True and header["prefetch_kv"] is True
                and header["trial"] == "PacedOnce" and header["tensor_ops"] is True
                and not any((half_head, fused_mlp, header.get("profile"),
                             header.get("reuse_prefix"))), "invalid INT8 prefetch trial")
    require(fused_mlp is False or (fused_mlp is True and half_head is False and half_attention is False
            and header["trial"] == "PacedOnce" and header["tensor_ops"] is True
            and header.get("int8_mlp") is True
            and not any(header.get(k) for k in ("profile", "prefetch_kv", "reuse_prefix"))),
            "invalid fused MLP trial")
    require(half_attention is False or (half_attention is True and half_head is False
            and header["trial"] == "PacedOnce" and header["tensor_ops"] is True
            and header.get("int8_mlp") is True
            and not any(header.get(k) for k in ("profile", "reuse_prefix"))),
            "invalid half attention trial")
    require(half_head is False or (half_head is True and header["trial"] == "PacedOnce"
            and header["tensor_ops"] is True and header.get("int8_mlp") is True
            and not any(header.get(k) for k in ("profile", "prefetch_kv", "reuse_prefix"))),
            "invalid half head trial")
    passes = {"Paced": 4, "PacedOnce": 1, "Paired": 4, "Soak": 26}
    require(header["trial"] in passes, "expected paced or paired playback")
    rounds = passes[header["trial"]]
    cases = card["cases"]
    names = sorted(cases, key=lambda name: (name[-2:], name))
    require(len(names) == 30 and len(rows) == rounds * len(names), "incomplete playback")
    previous_end = 0
    base = 0
    for index, row in enumerate(rows):
        turn, slot = divmod(index, len(names))
        timeline = PAIRS[turn] if paired else "Continuous"
        rotation = turn // 2 if paired else turn
        name = names[(slot + rotation * 7 + offset) % len(names)]
        require((row["round"], row["slot"], row["name"]) == (turn, slot, name) and
                row["mode"] == "Incremental" and row["ok"] is True, "wrong request or output")
        require(row.get("timeline", "Continuous") == timeline, "wrong timeline")
        if paired and (slot == 0 or timeline == "Isolated"):
            base = row["base_ns"]
            require(base >= previous_end, "backlog crossed isolated boundary")
        require(row.get("base_ns", base) == base, "clock changed within continuous playback")
        case = cases[name]
        duration = case["samples"] * SAMPLE_NS
        events = row["events"]
        require(len(events) == duration // STEP_NS + 1 and
                events[-1]["committed"] == case["text_sha256"], "missing event or wrong final")
        isolated_end = base
        if "tile_prefix" in header:
            require(all("checkpointed" in e and "full_rows" in e for e in events),
                    "missing checkpoint measurements")
        check_reuse(events, header.get("reuse_prefix", False), tile_prefix)
        for i, event in enumerate(events):
            require(event["due_ns"] == base + min((i + 1) * STEP_NS, duration),
                    "wrong audio deadline")
            require(event["steps"] > 0 and event["rows"] > 0 and
                    all(re.fullmatch("[0-9a-f]{64}", event[k]) for k in ("partial", "committed")),
                    "bad work or output hash")
            require(event.get("int8_mlp_calls", 0) ==
                    (event["steps"] - 1) * 87 * header.get("int8_mlp", False),
                    "wrong INT8 MLP count")
            if int8_prefetch or (header.get("int8_mlp") and "prefetch_calls" in event):
                require(event.get("prefetch_calls") == (event["steps"] - 1) * 22 * int8_prefetch,
                        "wrong INT8 prefetch count")
            if "half_head" in header or "half_head_calls" in event:
                require(event.get("half_head_calls") == (event["steps"] - 1 if half_head else 0),
                        "wrong FP16 head count")
            if "half_attention" in header or "half_attention_calls" in event:
                require(event.get("half_attention_calls") == (event["steps"] - 1) * 88 * half_attention,
                        "wrong FP16 attention count")
            if "fused_mlp" in header or "fused_mlp_calls" in event:
                require(event.get("fused_mlp_calls") == (event["steps"] - 1) * 29 * fused_mlp,
                        "wrong fused MLP count")
            require(("profile" in event) == header.get("profile", False), "missing profile")
            signature = tuple(event[k] for k in ("partial", "committed", "steps", "rows"))
            if "clip_offset" in header:
                require(re.fullmatch("[0-9a-f]{64}", event.get("ids_sha256", "")),
                        "missing choice digest")
                signature += (event["ids_sha256"],)
            if "profile" in event:
                check_profile(event)
            for model in ("encoder", "decoder"):
                count = event[model]["tensor_dispatches"]
                require((count > 0) == header["tensor_ops"], "unexpected TensorOps dispatch")
                signature += (count,)
            key = (name, i)
            require(signatures.setdefault(key, signature) == signature,
                    "changed captions or work across runs")
            event["delays"] = delays(event, previous_end, isolated_end)
            previous_end = event["end_ns"]
            isolated_end = event["due_ns"] + event["delays"]["isolated"]
        base += duration


def dist(values):
    values = sorted(values)
    if not values:
        return None
    return dict(zip(("median", "p95", "max"), (round(t, 3) for t in (
        median(values), values[math.ceil(0.95 * len(values)) - 1], values[-1]))))


def summarize(events):
    d = [e["delays"] for e in events]
    late = [x for x in d if x["delivery"] > STEP_NS]
    report = {
        "events": len(d),
        "steps": sum(e["steps"] for e in events),
        "late": len(late),
        "slow": sum(x["service"] > STEP_NS for x in d),
        "late_due_to_previous": sum(x["service"] <= STEP_NS < x["service"] + x["busy"]
                                    for x in late),
        "simulated_late_no_carry": sum(x["isolated"] > STEP_NS for x in d),
        "decoder_gpu_over_640": sum(e["decoder"]["gpu_ms"] > 640 for e in events),
        "prefill_only_gpu_ms": dist(e["decoder"]["gpu_ms"] for e in events if e["steps"] == 1),
        "prefill_only_events": sum(e["steps"] == 1 for e in events),
        "totals_ms": {},
    }
    for key in ("service", "wait", "delivery"):
        report[key + "_ms"] = dist(x[key] / PER_MS for x in d)
    totals = report["totals_ms"]
    totals["service"] = sum(x["service"] for x in d) / PER_MS
    for name in ("encoder", "decoder"):
        for key in ("gpu_ms", "wait_ms", "encode_ms"):
            totals[name + "_" + key[:-3]] = sum(e[name][key] for e in events)
    if "profile" in events[0]:
        profiles = [e["profile"] for e in events]
        prefills = [p["calls"][0] for p in profiles]
        tokens = [call for p in profiles for call in p["calls"][1:]]
        report["first_id_ms"] = dist(p["first_id_ms"] for p in profiles)
        for name, calls in (("prefill", prefills), ("token", tokens)):
            report[name + "_calls"] = len(calls)
            report[name + "_ms"] = dist(c["wall_ms"] for c in calls)
            for key in ("wall_ms", "gpu_ms", "wait_ms", "encode_ms"):
                totals[name + "_" + key[:-3]] = sum(c[key] for c in calls)
        totals["encoder_wall"] = sum(p["encoder_ms"] for p in profiles)
        totals["decoder_wall"] = sum(p["decoder_ms"] for p in profiles)
        totals["decoder_other"] = (totals["decoder_wall"] - totals["prefill_wall"]
                                    - totals["token_wall"])
        # Use the same events for every component, not the sum of their percentiles.
        tail = sorted(events, key=lambda e: -e["delays"]["service"])[:math.ceil(len(events) / 20)]
        report["slowest_five_percent"] = {
            "events": len(tail),
            "service_ms": round(sum(e["delays"]["service"] for e in tail) / PER_MS, 3),
            "token_ms": round(sum(c["wall_ms"] for e in tail
                                  for c in e["profile"]["calls"][1:]), 3),
        }
    report["totals_ms"] = {k: round(v, 3) for k, v in totals.items()}
    return report


def aggregate(rows):
    partials = [e for row in rows for e in row["events"][:-1]]
    events = [e for row in rows for e in row["events"]]
    deadlines = [e["due_ns"] for e in events]
    # Include EOF in the queue. Exclude the event just taken by the worker.
    peak = max(bisect_right(deadlines, e["start_ns"]) - i - 1 for i, e in enumerate(events))
    final = summarize([r["events"][-1] for r in rows])
    # Show how closely final decoding followed the last scheduled partial.
    final["late_last_packet_ms"] = dist(
        (group[-1]["due_ns"] - group[-2]["due_ns"]) / PER_MS
        for group in (r["events"] for r in rows)
        if len(group) >= 2 and group[-1]["delays"]["delivery"] > STEP_NS
    )
    return {"pending_behind_max": peak, "partial": summarize(partials), "final": final}


def contention(runs, card):
    """Match identical events in four Compare logs. Never impute audio deadlines."""
    require(len(runs) == 4, "need solo, concurrent A, concurrent B, solo")
    case = card["cases"]["zh-00"]
    windows = []
    samples = []
    expected = None
    for header, rows in runs:
        require(header["trial"] == "Compare" and header["profile"] and len(rows) == 14,
                "expected a profiled Compare run")
        origin = header["clock_unix_ns"]
        events = []
        for i, row in enumerate(rows):
            turn, slot = divmod(i, 2)
            mode = "Replay" if (turn + slot) % 2 else "Incremental"
            require((row["round"], row["slot"], row["name"], row["mode"]) ==
                    (turn, slot, "zh-00", mode) and row["ok"] is True and
                    len(row["events"]) == case["samples"] // 10240 + 1 and
                    row["events"][-1]["committed"] == case["text_sha256"],
                    "mismatched Compare workload")
            check_reuse(row["events"], mode == "Incremental" and header.get("reuse_prefix", False))
            for event in row["events"]:
                require(event["due_ns"] is None, "unexpected audio clock")
                check_profile(event)
                events.append(event)
        signatures = [tuple(e[k] for k in ("partial", "committed", "steps", "rows"))
                      for e in events]
        require(expected is None or signatures == expected, "changed Compare output or work")
        expected = signatures
        samples.append(events)
        windows.append((origin + events[0]["start_ns"], origin + events[-1]["end_ns"]))
    left = max(windows[1][0], windows[2][0])
    right = min(windows[1][1], windows[2][1])
    require(windows[0][1] <= min(windows[1][0], windows[2][0]) and left < right and
            max(windows[1][1], windows[2][1]) <= windows[3][0], "invalid process overlap")
    # Keep only partials of the incremental method at common positions in all four logs.
    n = case["samples"] // 10240 + 1
    indices = []
    for i in range(len(samples[0])):
        turn, slot = divmod(i // n, 2)
        if (turn + slot) % 2 or i % n == n - 1:
            continue
        if all(left <= runs[j][0]["clock_unix_ns"] + samples[j][i]["start_ns"] and
               runs[j][0]["clock_unix_ns"] + samples[j][i]["end_ns"] <= right for j in (1, 2)):
            indices.append(i)
    require(indices, "no matched events inside overlap")
    results = []
    for events in samples:
        chosen = [events[i] for i in indices]
        results.append({
            "events": len(chosen),
            "steps": sum(e["steps"] for e in chosen),
            "service_ms": dist((e["end_ns"] - e["start_ns"]) / PER_MS for e in chosen),
            "total_service_ms": round(sum(e["end_ns"] - e["start_ns"] for e in chosen) / PER_MS, 3),
            "decoder_ms": {key: round(sum(e["decoder"][key] for e in chosen), 3)
                           for key in ("gpu_ms", "wait_ms", "encode_ms")},
        })
    return {"overlap_ms": round((right - left) / PER_MS, 3), "runs": results}


def analyze(reference, logs, *, concurrent=False):
    card = json.loads(reference)
    digest = hashlib.sha256(reference).hexdigest()
    signatures = {}
    settings = None
    results = []
    for log in logs:
        with log.open(encoding="utf-8") as file:
            header = json.loads(next(file))
            rows = [json.loads(line) for line in file]
        require(header["revision"] == card["revision"] and header["reference"] == digest,
                "reference mismatch")
        current = (header["device"], header["tensor_ops"], header.get("prefetch_kv", False),
                   header.get("int8_mlp", False), header.get("reuse_prefix", False),
                   header.get("half_head", False), header.get("half_attention", False),
                   header.get("fused_mlp", False), header.get("clip_offset"))
        require(settings is None or settings == current, "device or backend changed")
        settings = current
        if concurrent:
            results.append((header, rows))
            continue
        check_run(header, rows, card, signatures)
        groups = {"continuous": [r for r in rows if r.get("timeline") != "Isolated"]}
        if header["trial"] == "Paired":
            groups["isolated"] = [r for r in rows if r["timeline"] == "Isolated"]
        results.append({
            "trial": header["trial"], "profile": header.get("profile", False),
            "start_ms": {k: header[k] for k in ("verify_ms", "model_ms", "sessions_ms")},
            "peak_mib": round(max(r["memory"]["peak_bytes"] for r in rows) / 2**20, 2),
            "rounds": [aggregate(rows[i:i+30]) for i in range(0, len(rows), 30)],
            **{k: aggregate(v) for k, v in groups.items()},
        })
    summary = contention(results, card) if concurrent else {"runs": results}
    return {"device": settings[0], "tensor_ops": settings[1], "reference": digest,
            "prefetch_kv": settings[2], "int8_mlp": settings[3], "reuse_prefix": settings[4],
            **({"half_head": True} if settings[5] else {}),
            **({"half_attention": True} if settings[6] else {}),
            **({"fused_mlp": True} if settings[7] else {}),
            **({"clip_offset": settings[8]} if settings[8] is not None else {}),
            **summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--concurrent", action="store_true",
                        help="Compare logs in order: solo, concurrent A, concurrent B, solo")
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(analyze(args.reference.read_bytes(), args.logs, concurrent=args.concurrent),
                     indent=2, allow_nan=False))
