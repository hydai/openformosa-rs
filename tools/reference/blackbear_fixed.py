"""D133. Validate continuous fixed-setting playback and previous-caption drafts."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median

if __package__:
    from . import blackbear_head_windows as hw, blackbear_interleaved as replay
    from .blackbear_stages import check, p95, read
else:
    import blackbear_head_windows as hw
    import blackbear_interleaved as replay
    from blackbear_stages import check, p95, read

# Freeze D131's union of per-run P95 positions BEFORE the new measurements.
TAIL = {(f"mixed-{clip:02}", i) for clip, indices in (
    (0, [6, 7, 13, 14]), (1, [3, 5, 6, 7, 13]), (2, [5, 9, 12]),
    (3, [4, 5, 6, 7, 8, 11]), (8, [4, 5]), (9, [7, 8, 9])) for i in indices}
ORDER = ("a1", "b1", "b2", "a2")
PAIRS = {"prefix": ("c1", "r1", "r2", "c2"), "head": ("b1", "v1", "v2", "b2")}


def measure(event, target, both, due, previous_end, *, head=False, keep=False, reused=0):
    sig = event["signature"]
    check(all(sig[k] == target[k] for k in hw.SIGNATURE if k != "reused"),
          "changed input, scores or transcript")
    check(sig["reused"] == reused and event.get("checkpointed", False) is keep
          and (not reused or keep) and (not keep or not target["final"]), "wrong prefix boundary")
    steps = target["steps"]
    n = steps-1
    check(event["due_ns"] == due and event["start_ns"] >= max(previous_end, due)
          and event["end_ns"] > event["start_ns"], "bad continuous clock")
    calls = event["profile"]["calls"]
    check(len(event["windows"]) == len(calls) == steps > 0 and target["reused"] == 0
          and target["encoder_tensor"] == 45 and target["decoder_tensor"] == 210
          and calls[0]["rows"] + reused == target["prefill"]["rows"]
          and event["int8_calls"] == 87*n and event["attention_calls"] == 88*n*both
          and event["prefetch_calls"] == 22*n*(both or head) and event["token_dispatches"] == 469*n
          and event["fused_mlp_calls"] == 0 and event["head_calls"] == n*head
          and event["decoder"]["tensor_dispatches"] == 210
          and event["decoder"]["split_attention_calls"] == 0, "wrong decoder work")
    hw.bp.check_profile(dict(event, steps=steps, rows=sig["rows"], reused_rows=reused))
    commands = [hw.parts(c, w) for c, w in zip(calls, event["windows"], strict=True)]
    draft, matched = event["draft"], event["matched"]
    check(type(draft) is type(matched) is int and 0 <= matched <= min(draft, n)
          and (not target["final"] and event["index"] > 0 or draft == 0), "invalid draft")
    return dict(steps=steps, draft=draft, matched=matched, final=target["final"], reused=reused,
                encoder=event["profile"]["encoder_ms"], token_gpu=sum(c["gpu"] for c in commands[1:]),
                decoder_other=event["profile"]["decoder_ms"]-event["decoder"]["gpu_ms"],
                delivery=(event["end_ns"]-due)/hw.bp.PER_MS,
                first=commands[1]["before_gpu"] if n else None,
                first_gpu=commands[1]["gpu"] if n else None,
                later_gpu=sum(c["gpu"] for c in commands[2:]),
                later_wait=sum(c["before_gpu"] for c in commands[2:]),
                prefill_gpu=commands[0]["gpu"], decode=event["profile"]["decoder_ms"])


def verify(path, tag, meta, card, reference, last_end, *, require_bytes=False):
    header, rows = read(path)
    both = tag.startswith("b")
    head = tag.startswith("v")
    if require_bytes or "attention_bytes" in header or "head_bytes" in header:
        check(header["attention_bytes"] == 297 * 2**20 * (tag[0] in "ab")
              and header["head_bytes"] == hw.PACKED * head, "wrong FP16 resident matrices")
    check(header["tag"] == tag and header["both"] is both
          and all(header[k] == meta[k] for k in ("device", "revision", "source", "baseline"))
          and last_end <= header["unix_ns"] <= header["clock_ns"]
          and all(0 <= header[k] < math.inf for k in ("verify_ms", "model_ms", "sessions_ms")),
          "wrong process order, model or setup")
    data = {}
    base = end = 0
    for name in sorted(reference, key=lambda s: (s[-2:], s)):
        length = card["cases"][name]["samples"]*hw.bp.SAMPLE_NS
        for i, target in enumerate(reference[name]):
            check(len(rows) > len(data), "truncated pass")
            e = rows[len(data)]
            check((e["name"], e["index"]) == (name, i), "wrong clip or position")
            due = base + min(length, (i+1)*hw.bp.STEP_NS)
            keep = tag.startswith("r") and not target["final"]
            reused = hw.bp.STREAM_PROMPT_ROWS + reference[name][i-1]["rows"] if keep and i else 0
            data[name, i] = measure(e, target, both, due, end, head=head, keep=keep, reused=reused)
            end = e["end_ns"]
        base += length
    check(len(rows) == len(data) == 240 and sum(e["steps"] for e in data.values()) == 2009,
          "incomplete workload")
    return header, data, header["clock_ns"]+end


def draft_report(events, width=8):
    matches = [e["matched"] for e in events]
    # The prefill already chooses the first ID. A single batch consuming m
    # correct inputs replaces m serial pushes, at a cost of at least one call.
    saved = sum(max(0, min(m, width)-1) for m in matches)
    calls = sum(e["steps"]-1 for e in events)
    return dict(count=len(events), offered=sum(e["draft"] > 0 for e in events),
                matched=sum(matches), median_matched=median(matches),
                at_least_four=sum(m >= 4 for m in matches), at_least_eight=sum(m >= 8 for m in matches),
                calls=calls, max_calls_saved=saved, fraction=saved/calls if calls else 0.)


def onset(rows):
    first = [e["first"] for e in rows]
    return dict(count=len(rows), median_ms=median(first), p95_ms=p95(first),
                over_7ms=sum(v >= 7 for v in first), first_gpu_ms=fmean(e["first_gpu"] for e in rows),
                prefill_gpu_ms=fmean(e["prefill_gpu"] for e in rows),
                later_gpu_ms=fmean(e["later_gpu"] for e in rows), later_wait_ms=fmean(e["later_wait"] for e in rows),
                decode_ms=fmean(e["decode"] for e in rows), delivery_ms=fmean(e["delivery"] for e in rows))


def summarize(data):
    parts = [e for e in data.values() if not e["final"]]
    finals = [e for e in data.values() if e["final"]]
    prior = [e for (name, i), e in data.items() if not e["final"] and i > 0
             and e["steps"] > 1 and data[name, i-1]["steps"] == 1]
    fixed = [data[k] for k in sorted(TAIL)]
    check(len(parts) == 210 and len(finals) == 30 and len(prior) == 24
          and all(not e["final"] and 12 <= e["steps"] <= 24 for e in fixed), "changed groups")
    limit = p95([e["delivery"] for e in parts])
    metrics = ("delivery", "encoder", "prefill_gpu", "token_gpu", "decoder_other")
    means = {group: {k: fmean(e[k] for e in rows) for k in metrics}
             for group, rows in (("all", parts), ("fixed", fixed))}
    return dict(fixed=onset(fixed), prior_prefill=onset(prior), partial_mean_ms=means,
                reused_rows=sum(e["reused"] for e in parts),
                reuse_events=sum(e["reused"] > 0 for e in parts),
                prior_at_p95=sum(e["delivery"] >= limit for e in prior),
                partial_p95_ms=limit, final_p95_ms=p95([e["delivery"] for e in finals]),
                overdue=sum(e["delivery"] > 640 for e in parts))


def block_stats(row, expected, draft, position):
    order = "ADDA" if position % 2 == 0 else "DAAD"
    check(row["order"] == order and len(row["runs"]) == 4
          and all(row["signature"][k] == expected[k] for k in hw.SIGNATURE), "wrong draft replay")
    runs = {"A": [], "D": []}
    for label, run in zip(order, row["runs"], strict=True):
        offered = min(8, draft["draft"]) if label == "D" else 0
        checked = offered if offered >= 2 and draft["matched"] else 0
        accepted = checked if draft["matched"] >= checked else 0
        check((run["offered"], run["checked"], run["accepted"], run["restores"], run["singles"])
              == (offered, checked, accepted, int(accepted < checked), expected["steps"]-1-accepted)
              and 0 < run["gpu_ms"] <= run["wall_ms"] < math.inf, "wrong block, fallback or timing")
        runs[label].append(run)
    return runs


def block_report(items):
    counts = {k: sum(row["D"][0][k] for row in items)
              for k in ("accepted", "singles", "restores")}
    counts["checks"] = sum(row["D"][0]["checked"] > 0 for row in items)
    counts["net_calls_saved"] = counts["accepted"]-counts["checks"]-counts["restores"]
    result = dict(count=len(items), **counts)
    for metric in ("wall_ms", "gpu_ms"):
        a, d = ([fmean(r[label][i][metric] for r in items) for i in range(2)] for label in "AD")
        saved = [x-y for x, y in zip(a, d, strict=True)]
        result[metric] = dict(serial=a, draft=d, saved=saved, repeat=abs(a[0]-a[1]),
                              passed=min(saved) > abs(a[0]-a[1]))
    return result


def verify_blocks(path, meta, ref, data):
    header, rows = read(path)
    check(all(header[k] == meta[k] for k in ("device", "revision", "source", "baseline"))
          and header["audited"] == list(range(2, 9)) and header["width"] == 8
          and header["preflight"] == len(rows) == 210, "wrong verification corpus or audit")
    by_key = {}
    keys = [k for k, e in data.items() if not e["final"]]
    for i, (row, key) in enumerate(zip(rows, keys, strict=True)):
        name, index = key
        check((row["name"], row["index"]) == key, "changed draft order")
        by_key[key] = block_stats(row, ref[name][index], data[key], i)
    groups = {"accepted": [], "rejected": [], "skipped": []}
    for item in by_key.values():
        block = item["D"][0]
        key = "accepted" if block["accepted"] else "rejected" if block["restores"] else "skipped"
        groups[key].append(item)
    return dict(all=block_report(list(by_key.values())),
                fixed=block_report([by_key[k] for k in sorted(TAIL)]),
                **{k: block_report(items) if items else None for k, items in groups.items()})


def compare(reports, order):
    result = {}
    for metric in ("partial_p95_ms", "final_p95_ms"):
        a1, b1, b2, a2 = (reports[tag][metric] for tag in order)
        result[metric] = dict(saved=[a1-b1, a2-b2], repeat=abs(a1-a2),
                              passed=min(a1-b1, a2-b2) > abs(a1-a2))
    a1, b1, b2, a2 = (reports[tag]["overdue"] for tag in order)
    result["passed"] = all(r["passed"] for r in result.values()) and b1 <= a1 and b2 <= a2
    return result


def analyze(card, baseline, folder, blocks=None, pair=None):
    meta, ref = hw.control(card, baseline)
    replay.positions(card, ref)
    order = PAIRS[pair] if pair else ORDER
    check({p.stem for p in folder.glob("*.jsonl")} == set(order), "need four fixed-setting passes")
    last_end, reports, all_drafts = 0, {}, None
    for tag in order:
        header, data, last_end = verify(folder/f"{tag}.jsonl", tag, meta, card, ref, last_end,
                                        require_bytes=bool(pair))
        reports[tag] = dict(summarize(data), setup=header)
        drafts = {k: (v["draft"], v["matched"]) for k, v in data.items()}
        check(all_drafts is None or drafts == all_drafts, "drafts changed across passes")
        all_drafts = drafts
    if pair:
        check(blocks is None, "drafts require original fixed passes")
        return dict(runs=reports, comparison=compare(reports, order))
    a1, b1, b2, a2 = (reports[tag]["fixed"]["median_ms"] for tag in ORDER)
    noise = abs(a1-a2)
    overall = draft_report([e for e in data.values() if not e["final"]])
    tail = draft_report([data[k] for k in sorted(TAIL)])
    return dict(runs=reports, repeat_ms=noise,
                sustained=min(b1, b2) >= 7 and min(b1-a1, b2-a2) > noise,
                drafts=dict(all=overall, fixed=tail),
                blocks=verify_blocks(blocks, meta, ref, data) if blocks else None,
                try_verification=tail["median_matched"] >= 4 and overall["fraction"] >= .25)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--blocks", type=Path)
    parser.add_argument("--pair", choices=PAIRS)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(json.loads(args.reference.read_bytes()), args.baseline, args.folder, args.blocks, args.pair),
                     indent=2, allow_nan=False))
