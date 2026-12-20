"""Compare paced BlackBear trials for INT8, MLP fusion, FP16 projections, KV prefetch or prefix reuse."""

import argparse
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from . import blackbear_profile as bp
    from .blackbear_prefix import compare_clip, padded_rows, prefill_tile_rows
    from .blackbear_stages import captions, check, p95, read
else:
    import blackbear_profile as bp
    from blackbear_prefix import compare_clip, padded_rows, prefill_tile_rows
    from blackbear_stages import captions, check, p95, read

# Both candidates share the same unmodified first and last FP32 controls.
ORDER = ("a1", "b1", "c1", "c2", "b2", "a2")
INT8_ORDER = ("a1", "b1", "b2", "a2")
ATTENTION_ORDER = ("a1", "h1", "p1", "b1", "b2", "p2", "h2", "a2")
ATTENTION_OPTIONS = {"b": "attention_prefetch", "h": "half_attention", "p": "prefetch_kv"}
OPTIONS = {"b": "int8_mlp", "c": "reuse_prefix"}
CHECKPOINT_OPTIONS = {"b": "reuse_prefix", "c": "tile_prefix"}


def by_event(rows):
    partials = [e for row in rows for e in row["events"][:-1]]
    finals = [row["events"][-1] for row in rows]
    return {"partial": partials, "final": finals}


def describe(header, rows):
    report = bp.aggregate(rows)
    groups = by_event(rows)
    for name, events in groups.items():
        # Use ns for thresholds. Percentiles presented by bp.aggregate are rounded to us.
        report[name]["p95_ns"] = p95([e["delays"]["delivery"] for e in events])
        report[name]["blocked"] = sum(e["delays"]["busy"] > 0 for e in events)
    events = groups["partial"] + groups["final"]
    # Retain D115's 33 ms tail. D126 also tracks the 1 ms tail independently
    # of which event happens to occupy the final P95 rank.
    tails = ("mixed-03", "mixed-04") if "half_attention" in header else ("mixed-03",)
    for row in rows:
        if row["name"] in tails and len(row["events"]) >= 2:
            partial, final = row["events"][-2:]
            report[row["name"].replace("-", "_")] = {
                "gap_ms": (final["due_ns"] - partial["due_ns"]) / bp.PER_MS,
                "last_partial_ms": partial["delays"]["delivery"] / bp.PER_MS,
                **{key + "_ms": final["delays"][key] / bp.PER_MS
                   for key in ("busy", "wait", "service", "delivery")},
            }
    report.update(
        setup_ms={k: header[k] for k in ("verify_ms", "model_ms", "sessions_ms")},
        peak_mib=round(max(r["memory"]["peak_bytes"] for r in rows) / 2**20, 2),
        int8_calls=sum(e["int8_mlp_calls"] for e in events),
        reused_rows=sum(e["reused_rows"] for e in events),
        reuse_hits=sum(e["reused_rows"] > 0 for e in events),
    )
    if "tile_prefix" in header:
        report["checkpoints"] = sum(e["checkpointed"] for e in events)
    if "half_head" in header:
        report["half_head_calls"] = sum(e["half_head_calls"] for e in events)
    if "half_attention" in header:
        report["half_attention_calls"] = sum(e["half_attention_calls"] for e in events)
    if "fused_mlp" in header:
        report["fused_mlp_calls"] = sum(e["fused_mlp_calls"] for e in events)
    return report


def comparison(reports, option, event, control="a"):
    a1, a2 = (reports[control + turn][event] for turn in ("1", "2"))
    b1, b2 = (reports[option + turn][event] for turn in ("1", "2"))
    noise = abs(a1["p95_ns"] - a2["p95_ns"])
    savings = [a["p95_ns"] - b["p95_ns"] for a, b in ((a1, b1), (a2, b2))]
    late_delta = [b["late"] - a["late"] for a, b in ((a1, b1), (a2, b2))]
    passed = min(savings) > noise and (event != "partial" or max(late_delta) <= 0)
    return dict(repeat_delta_ms=noise / bp.PER_MS, passed=passed,
                saved_ms=[v / bp.PER_MS for v in savings], late_delta=late_delta)


def delivery_parts(event):
    """Non-overlapping pieces of delivery, in ms. Both waits already include the GPU."""
    delays = event["delays"]
    values = dict(busy=delays["busy"] / bp.PER_MS,
                  other_wait=(delays["wait"] - delays["busy"]) / bp.PER_MS)
    remaining = delays["service"] / bp.PER_MS
    for name in ("encoder", "decoder"):
        timing = event[name]
        gpu, wait, encode = (timing[k] for k in ("gpu_ms", "wait_ms", "encode_ms"))
        check(all(math.isfinite(t) and t >= 0 for t in (gpu, wait, encode))
              and gpu <= wait + 1e-6, "invalid command interval")
        values[name + "_gpu"] = gpu
        values[name + "_wait_minus_gpu"] = wait - gpu
        values[name + "_encode"] = encode
        remaining -= wait + encode
    check(remaining >= -1e-6, "command intervals exceed service")
    values["outside_commands"] = remaining
    return values


def boundary_components(runs, reports, kind, option="b", control="a"):
    """Partition delivery at the exact percentile. Use all ties, never add GPU to wait."""
    positions, summary = {}, {}
    for tag, rows in runs.items():
        if tag[0] not in (control, option):
            continue
        events = by_event(rows)[kind]
        boundary = reports[tag][kind]["p95_ns"]
        indices = {i for i, e in enumerate(events) if e["delays"]["delivery"] == boundary}
        check(indices, "missing percentile event")
        positions[tag] = indices
        parts = {}
        for i in indices:
            for name, ms in delivery_parts(events[i]).items():
                parts[name] = parts.get(name, 0.) + ms
        summary[tag] = dict(ties=len(indices), mean_ms={k: v / len(indices) for k, v in parts.items()})
    # check_run enforces the same clip and packet order across these paced passes.
    same = [positions[control + t] == positions[option + t] for t in ("1", "2")]
    return dict(same_events=same, runs=summary)


def paired_times(times, option, units_per_ms, control="a"):
    """Compare identical events in each direction, preserving native timing units."""
    pairs = [(times[control + turn], times[option + turn]) for turn in ("1", "2")]
    return dict(saved_ms=[(sum(a) - sum(b)) / units_per_ms for a, b in pairs],
                wins=[sum(x > y for x, y in zip(a, b, strict=True)) for a, b in pairs])


def service_groups(runs, option, *, stages=False, control="a"):
    """Only explain the observed work. Never substitute these groups for delivery."""
    workloads = {}
    for tag, rows in runs.items():
        split = by_event(rows)
        partials = split["partial"]
        groups = {
            "prefill_only": [e for e in partials if e["steps"] == 1],
            "steps_2_to_8": [e for e in partials if 2 <= e["steps"] <= 8],
            "steps_9_plus": [e for e in partials if e["steps"] > 8],
            "first": [r["events"][0] for r in rows if len(r["events"]) > 1],
            "later": [e for r in rows for e in r["events"][1:-1]],
        }
        if stages:
            groups["final"] = split["final"]
        for name, events in groups.items():
            if events:
                workloads.setdefault(name, {})[tag] = events
    result = {}
    for name, group in workloads.items():
        times = {tag: [e["delays"]["service"] for e in events] for tag, events in group.items()}
        result[name] = dict(events=len(times[control + "1"]), **paired_times(times, option, bp.PER_MS, control))
        if stages:
            # Aligned by check_run; first and later overlap the step-count groups.
            result[name]["tokens"] = sum(e["steps"] - 1 for e in group[control + "1"])
            parts = {tag: [delivery_parts(e) for e in events] for tag, events in group.items()}
            result[name]["delivery_parts"] = {
                key: paired_times({tag: [e[key] for e in events] for tag, events in parts.items()},
                                  option, 1, control)
                for key in parts[control + "1"][0]
            }
    return result


def checkpoint_counts(clips, min_rows, tile):
    """Replay shapes only. Skipping a checkpoint clears it for the next partial."""
    saves = hits = smaller = blocks = 0
    for clip in clips:
        previous = False
        for rows, reduction in clip:
            keep = rows >= min_rows
            saves += keep
            if previous and keep:
                hits += 1
                smaller += reduction > 0
                blocks += reduction
            previous = keep
    return dict(checkpoints=saves, reuse_hits=hits, smaller=smaller, padded_rows_saved=blocks * tile)


def group_times(runs, positions, control="a"):
    """Pair complete service and decoder GPU times only at matching clip/event slots."""
    stats = dict(events=len(positions))
    for field, section, metric, units in (("service", "delays", "service", bp.PER_MS),
                                           ("decoder_gpu", "decoder", "gpu_ms", 1)):
        times = {tag: [runs[tag][slot]["events"][i][section][metric] for slot, i in positions]
                 for tag in (control + "1", "c1", "c2", control + "2")}
        stats[field] = paired_times(times, "c", units, control)
        drift = sum(times[control + "1"]) - sum(times[control + "2"])
        stats[field]["repeat_delta_ms"] = abs(drift) / units
    return stats


def prefix_groups(paths, runs, device, tensor_ops, revision):
    """D117 supplies row counts only. Every time below is from a paced run."""
    tile = prefill_tile_rows(tensor_ops)
    expected = captions(runs["a1"])

    def by_name(path, reuse):
        header, rows = read(path)
        check(header["device"] == device and header["revision"] == revision
              and header.get("tile_prefix", False) is False
              and header["tensor_ops"] is tensor_ops and header["reuse_prefix"] is reuse,
              "wrong prefix backend or variant")
        check(len(rows) == len(expected) and captions(rows) == expected,
              "prefix captions or work changed")
        return {r["name"]: r for r in rows}

    # D117 uses name order, whereas the paced clock interleaves languages.
    control_path, reuse_path = paths
    original = by_name(control_path, False)
    reused = by_name(reuse_path, True)
    groups, clips = {}, []
    for slot, row in enumerate(runs["a1"]):
        base, variant = original[row["name"]], reused[row["name"]]
        compare_clip(base, variant, tensor_ops)
        shapes = []
        for i, e in enumerate(row["events"]):
            left, right = base["events"][i], variant["events"][i]
            check(e["encoder"]["tensor_dispatches"] == left["encoder_tensor"]
                  and e["decoder"]["tensor_dispatches"] == left["decoder_tensor"]
                  and all(runs[tag][slot]["events"][i]["reused_rows"] == right["reused"]
                          for tag in ("c1", "c2")), "prefix dispatch or reuse mismatch")
            if right["final"]:
                continue
            before, after = left["prefill"]["rows"], right["prefill"]["rows"]
            check(0 < after <= before <= 256, "expected a single prefill chunk")
            blocks = (padded_rows(before, tile) - padded_rows(after, tile)) // tile
            shapes.append((before, blocks))
            if right["reused"]:
                groups.setdefault(min(blocks, 3), []).append((slot, i, blocks))
        clips.append(shapes)

    result = {}
    for key, positions in sorted(groups.items()):
        stats = dict(events=len(positions), padded_rows_saved=sum(b * tile for _, _, b in positions))
        stats.update(group_times(runs, [(slot, i) for slot, i, _ in positions]))
        result[str(key) if key < 3 else "3+"] = stats
    # A full tile may be worth saving before the next audio packet crosses it.
    policies = {str(n): checkpoint_counts(clips, n, tile) for n in (1, tile, tile + 1)}
    return dict(tile_rows=tile, groups=result, simulated_min_rows=policies)


def tile_analysis(paths, runs, reports, device, revision):
    """Verify the three independent diagnostic traces before comparing timed checkpoint choices."""
    diagnostics = {}
    expected = captions(runs["a1"])
    for option, path in zip("abc", paths, strict=True):
        header, rows = read(path)
        check(header["device"] == device and header["revision"] == revision
              and header["tensor_ops"] is True and header.get("tile_prefix") is (option == "c")
              and header["reuse_prefix"] is (option != "a"), "wrong checkpoint diagnostics")
        check(len(rows) == len(expected) and captions(rows) == expected, "changed diagnostic captions")
        diagnostics[option] = {r["name"]: r for r in rows}

    groups = {}
    for slot, row in enumerate(runs["a1"]):
        base, always, tile = (diagnostics[key][row["name"]] for key in "abc")
        compare_clip(base, always, True)
        compare_clip(base, tile, True, tile_prefix=True)
        for i, original in enumerate(base["events"]):
            full = original["prefill"]["rows"]
            for tag, clips in runs.items():
                measured = clips[slot]["events"][i]
                diag = diagnostics[tag[0]][row["name"]]["events"][i]
                check(measured.get("full_rows") == full
                      and measured["checkpointed"] is diag.get("checkpointed")
                      and measured["reused_rows"] == diag["reused"]
                      and measured["encoder"]["tensor_dispatches"] == diag["encoder_tensor"]
                      and measured["decoder"]["tensor_dispatches"] == diag["decoder_tensor"],
                      "checkpoint work differs from diagnostics")
            if not original["final"]:
                event = tile["events"][i]
                phase = "reuse" if event["reused"] else "save" if event["checkpointed"] else "skip"
                groups.setdefault(phase, []).append((slot, i))
    # Classify every arm by the same C decision for that event. Include ties
    # at the measured P95; never pool latencies across different processes.
    distinct = set()
    for tag, clips in runs.items():
        threshold = reports[tag]["partial"]["p95_ns"]
        tail = []
        counts = {}
        for name, positions in groups.items():
            counts[name] = 0
            for slot, i in positions:
                event = clips[slot]["events"][i]
                if event["delays"]["delivery"] >= threshold:
                    distinct.add((clips[slot]["name"], i))
                    counts[name] += 1
                    tail.append(event)
        steps = [e["steps"] for e in tail]
        reports[tag]["partial"]["at_or_above_p95"] = dict(
            by_tile_decision=counts, steps_range=[min(steps), max(steps)],
            blocked=sum(e["delays"]["busy"] > 0 for e in tail))
    return dict(partial=comparison(reports, "c", "partial", "b"),
                final=comparison(reports, "c", "final", "b"),
                groups={name: group_times(runs, positions, "b") for name, positions in groups.items()},
                distinct_tail_events=len(distinct),
                distinct_mixed_tail_events=sum(name.startswith("mixed-") for name, _ in distinct))


def analyze(reference, directory, baseline=None, prefix_pair=None, tile_trials=None, *,
            int8_only=False, half_head=False, half_attention=False, fused_mlp=False,
            int8_prefetch=False, attention_matrix=False):
    tile = tile_trials is not None
    # These comparisons use INT8 on both sides, changing one decoder option.
    variants = dict(half_head=half_head, half_attention=half_attention, fused_mlp=fused_mlp,
                    prefetch_kv=int8_prefetch)
    check(sum((tile, prefix_pair is not None, int8_only, attention_matrix, *variants.values())) <= 1,
          "select one comparison")
    extra = next((name for name, enabled in variants.items() if enabled), None)
    options = CHECKPOINT_OPTIONS if tile else OPTIONS
    order = ORDER
    if int8_only or extra or attention_matrix:
        check(not any((directory / f"{tag}.jsonl").exists() for tag in ("c1", "c2")),
              "unexpected third candidate in INT8 pair")
        if attention_matrix:
            options, order = ATTENTION_OPTIONS, ATTENTION_ORDER
        else:
            check(not any((directory / f"{tag}.jsonl").exists() for tag in ("h1", "p1", "h2", "p2")),
                  "unexpected attention arms in INT8 pair")
            options, order = {"b": extra or "int8_mlp"}, INT8_ORDER
    decision = {"half_attention": "D126", "fused_mlp": "D128", "prefetch_kv": "D129"}.get(extra)
    if attention_matrix:
        decision = "D130"
    card = json.loads(reference)
    digest = hashlib.sha256(reference).hexdigest()
    expected = None
    if baseline is not None:
        header, original = read(baseline)
        check(header["trial"] == "Paced" and header["reference"] == digest
              and header["revision"] == card["revision"]
              and not any(header.get(k, False) for k in
                          ("profile", "int8_mlp", "reuse_prefix", "prefetch_kv")),
              "invalid D114 baseline")
        bp.check_run(header, original, card, {})
        expected = captions(original[:30])

    settings = None
    previous_end = 0
    signatures, reports, runs = {}, {}, {}
    for tag in order:
        header, rows = read(directory / f"{tag}.jsonl")
        variant = options.get(tag[0])
        combined = variant == "attention_prefetch"
        current = header["device"], header["tensor_ops"]
        check(header["trial"] == "PacedOnce" and header["profile"] is False and "clip_offset" not in header
              and header["device"].startswith("metal:") and isinstance(header["tensor_ops"], bool)
              and (settings is None or current == settings)
              and header["prefetch_kv"] is (combined or variant == "prefetch_kv")
              and header["int8_mlp"] is (attention_matrix or extra is not None or variant == "int8_mlp")
              and header.get("half_head", False) is (variant == "half_head")
              and header.get("half_attention", False) is (combined or variant == "half_attention")
              and (not attention_matrix or (header["tensor_ops"] and variants.keys() <= header.keys()
                                            and header.get("attention_prefetch") is combined))
              and header.get("fused_mlp", False) is (variant == "fused_mlp")
              and (not extra or (header["tensor_ops"] and extra in header))
              and (not half_attention or "half_head" in header)
              and (not fused_mlp or ("half_head" in header and "half_attention" in header))
              and (not int8_prefetch or variants.keys() <= header.keys())
              and header["reuse_prefix"] is (variant in ("reuse_prefix", "tile_prefix"))
              and header.get("tile_prefix", False) is (variant == "tile_prefix")
              and (not tile or (header["tensor_ops"] and "tile_prefix" in header)),
              "wrong backend or candidate")
        settings = current
        check(header["reference"] == digest and header["revision"] == card["revision"],
              "reference mismatch")
        # Wall-clock timestamps are only used to reject overlapping or reversed
        # runs. All latency and deadline calculations use the process monotonic clock.
        start = header["unix_ms"] * bp.PER_MS
        origin = header["clock_unix_ns"]
        check(previous_end <= start <= origin
              and all(math.isfinite(header[k]) and header[k] >= 0
                      for k in ("verify_ms", "model_ms", "sessions_ms")),
              "invalid process order or setup")
        bp.check_run(header, rows, card, signatures)
        check(expected is None or captions(rows) == expected, "changed D114 output or work")
        for row in rows:
            for e in row["events"]:
                if decision:
                    check(e["encoder"]["tensor_dispatches"] == 45
                          and e["decoder"]["tensor_dispatches"] == 210,
                          f"unexpected {decision} prefill")
                check(e.get("prefetch_calls") == (e["steps"] - 1) * 22 * header["prefetch_kv"]
                      and e["decoder"]["split_attention_calls"] == 0
                      and e["end_ns"] > e["start_ns"] and e["decoder"]["gpu_ms"] > 0,
                      "unexpected dispatch or duration")
        previous_end = origin + rows[-1]["events"][-1]["end_ns"]
        runs[tag] = rows
        reports[tag] = describe(header, rows)
        if int8_prefetch or attention_matrix:
            reports[tag]["prefetch_calls"] = sum(e["prefetch_calls"] for row in rows for e in row["events"])

    results = {}
    pairs = [(name, option, "a") for option, name in options.items()]
    if attention_matrix:
        pairs.extend([("both_vs_half_attention", "b", "h"), ("both_vs_prefetch", "b", "p")])
    for name, option, control in pairs:
        result = results[name] = dict(partial=comparison(reports, option, "partial", control),
                                      final=comparison(reports, option, "final", control))
        stages = fused_mlp or int8_prefetch or attention_matrix
        key = "service_by_group" if stages else "partial_service"
        result[key] = service_groups(runs, option, stages=stages, control=control)
        if extra or attention_matrix:
            result["at_p95"] = {kind: boundary_components(runs, reports, kind, option, control)
                                for kind in ("partial", "final")}
        if attention_matrix:
            result["peak_delta_mib"] = [round(reports[option+t]["peak_mib"] - reports[control+t]["peak_mib"], 2)
                                        for t in ("1", "2")]
    if prefix_pair is not None:
        results["reuse_prefix"]["tiles"] = prefix_groups(prefix_pair, runs, *settings, card["revision"])
    if tile:
        results["tile_vs_reuse"] = tile_analysis(tile_trials, runs, reports, settings[0], card["revision"])
    return dict(reference=digest, revision=card["revision"], checked_d114=baseline is not None,
                device=settings[0], tensor_ops=settings[1], runs=reports, candidates=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="also verify output against D114 paced logs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--int8-only", action="store_true",
                      help="D122: compare FP32 and INT8 only (a1, b1, b2, a2)")
    mode.add_argument("--half-head", action="store_true",
                      help="D123: compare INT8 MLP with and without FP16 output (a1, b1, b2, a2)")
    mode.add_argument("--half-attention", action="store_true",
                      help="D126: compare INT8 MLP with and without FP16 Q/K/V/O (a1, b1, b2, a2)")
    mode.add_argument("--fused-mlp", action="store_true",
                      help="D128: compare separate and fused INT8 gate, up and SwiGLU (a1, b1, b2, a2)")
    mode.add_argument("--int8-prefetch", action="store_true",
                      help="D129: compare INT8 MLP with and without KV prefetch (a1, b1, b2, a2)")
    mode.add_argument("--attention-matrix", action="store_true",
                      help="D130: cross FP16 attention and KV prefetch (a1 h1 p1 b1 b2 p2 h2 a2)")
    mode.add_argument("--prefix-pair", type=Path, nargs=2, metavar=("CONTROL", "REUSE"),
                      help="group paced savings by row tiles using matching D117 logs")
    mode.add_argument("--tile-trials", type=Path, nargs=3, metavar=("CONTROL", "REUSE", "TILE"),
                      help="D121: B always saves, C saves at 64 rows. Verify all three diagnostic logs")
    parser.add_argument("directory", type=Path, help="directory of paced-once JSONL files")
    args = parser.parse_args()
    print(json.dumps(analyze(args.reference.read_bytes(), args.directory, args.baseline,
                             args.prefix_pair, args.tile_trials, int8_only=args.int8_only,
                             half_head=args.half_head, half_attention=args.half_attention,
                             fused_mlp=args.fused_mlp, int8_prefetch=args.int8_prefetch,
                             attention_matrix=args.attention_matrix),
                     indent=2, allow_nan=False))
