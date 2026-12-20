"""D131. Freeze D130 choices and tails, then verify two BAAB playback orders."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path

if __package__:
    from . import blackbear_paced as paced
    from . import blackbear_profile as bp
    from .blackbear_stages import check, read
else:
    import blackbear_paced as paced
    import blackbear_profile as bp
    from blackbear_stages import check, read

ORDER = ("b1", "a1", "a2", "b2")
OFFSETS = (0, 7)
FIELDS = ("partial", "committed", "rows", "steps")
# D130 A1/B1. Rebuilding the reference on another machine must not select
# different clips just because the new timings crossed zero.
D130_SLOWER = ("nan-04", "nan-05", "nan-06", "nan-07", "zh-00", "zh-04", "zh-08", "zh-09")


def delivery(event):
    return event["end_ns"] - event["due_ns"]


def freeze(reference, baseline, previous, corpus):
    """Create the fixed event and tail sets before timing the new binary."""
    old = paced.analyze(reference, previous, baseline, attention_matrix=True)
    header, traces = read(corpus)
    check(header["order"] == [None, "Attention", "Prefetch", "AttentionPrefetch"]
          and header["positions"] == [] and header["revision"] == old["revision"]
          and header["source"] == json.loads(reference)["source"]
          and header["device"] == old["device"] and header["tensor_ops"] is True
          and header["int8_mlp"] is True, "wrong D130 corpus")
    _, a = read(previous / "a1.jsonl")
    _, b = read(previous / "b1.jsonl")
    expected = {r["name"]: [] for r in a}
    previous_events = {(r["name"], i): e for r in a for i, e in enumerate(r["events"])}
    signatures = {}
    seen = set()
    for row in traces:
        key = row["name"], row["index"]
        slot = row["slot"]
        sig = row["signature"]
        check(key in previous_events and slot in range(4) and (slot, key) not in seen
              and row["differences"] == [] and row["first_changed_id_index"] is None
              and re.fullmatch("[0-9a-f]{64}", sig["ids"])
              and signatures.setdefault(key, sig) == sig, "invalid D130 token trace")
        seen.add((slot, key))
    check(len(seen) == 4*len(previous_events), "incomplete D130 token trace")
    for (name, i), e in previous_events.items():
        sig = signatures[name, i]
        check(all(sig[k] == e[k] for k in FIELDS) and sig["reused"] == 0
              and (sig["encoder_tensor"], sig["decoder_tensor"]) == (45, 210),
              "D130 paced and token traces disagree")
        expected[name].append({**{k: e[k] for k in FIELDS}, "full_rows": e["full_rows"],
                               "ids_sha256": sig["ids"]})
    short = sorted(name for name, events in expected.items() if events[-1]["steps"] <= 8)
    observed = sorted(x["name"] for x, y in zip(a, b, strict=True)
                      if delivery(x["events"][-1]) < delivery(y["events"][-1]))
    check(len(short) == 20 and set(D130_SLOWER) <= set(short), "not the original D130 tail groups")
    plan = dict(reference=old["reference"], device=old["device"], revision=old["revision"],
                corpus=hashlib.sha256(corpus.read_bytes()).hexdigest(),
                short=short, slower=list(D130_SLOWER), expected=expected)
    if observed != plan["slower"]:
        plan["observed_on_rebuild"] = observed
    return plan


def verify(path, plan, card, offset, tag, previous_end=0):
    """Check by clip and packet, never by the old slot after rotation."""
    header, rows = read(path)
    both = tag.startswith("b")
    check(header["reference"] == plan["reference"] and header["revision"] == plan["revision"]
          and header["device"] == plan["device"] and header["device"].startswith("metal:")
          and header.get("clip_offset") == offset and header["trial"] == "PacedOnce"
          and header["profile"] is False and header["int8_mlp"] is True
          and header["tensor_ops"] is True
          and all(header.get(k) is both for k in ("attention_prefetch", "half_attention", "prefetch_kv"))
          and all(header.get(k) is False for k in ("half_head", "fused_mlp", "reuse_prefix", "tile_prefix")),
          "wrong D131 backend, offset or combination")
    origin = header["clock_unix_ns"]
    check(previous_end <= header["unix_ms"]*bp.PER_MS <= origin
          and all(math.isfinite(header[k]) and header[k] >= 0
                  for k in ("verify_ms", "model_ms", "sessions_ms")), "invalid D131 process order or setup")
    bp.check_run(header, rows, card, {})
    for row in rows:
        name = row["name"]
        check(row["timeline"] == "Continuous" and "base_ns" in row, "missing audio clock")
        for i, (e, expected) in enumerate(zip(row["events"], plan["expected"][name], strict=True)):
            check(all(e[k] == expected[k] for k in (*FIELDS, "full_rows", "ids_sha256")),
                  f"changed choices, output or work at {name} packet {i}")
            check(e["encoder"]["tensor_dispatches"] == 45 and e["decoder"]["tensor_dispatches"] == 210
                  and e["decoder"]["split_attention_calls"] == e["reused_rows"] == 0
                  and not e["checkpointed"] and e["prefetch_calls"] == (e["steps"]-1)*22*both
                  and e["end_ns"] > e["start_ns"] and e["decoder"]["gpu_ms"] > 0,
                  f"unexpected dispatches or timing at {name} packet {i}")
            paced.delivery_parts(e)
    report = paced.describe(header, rows)
    report["prefetch_calls"] = sum(e["prefetch_calls"] for r in rows for e in r["events"])
    return rows, report, origin + rows[-1]["events"][-1]["end_ns"]


def tails(runs, names):
    """Track individual paired changes in ms without counting GPU time twice."""
    by_name = {tag: {r["name"]: r["events"][-1] for r in rows} for tag, rows in runs.items()}
    result = {}
    for name in names:
        pairs = []
        for turn in "12":
            a, b = (by_name[arm+turn][name] for arm in "ab")
            left, right = paced.delivery_parts(a), paced.delivery_parts(b)
            saved = {k: left[k]-right[k] for k in left}
            delta = (delivery(a)-delivery(b))/bp.PER_MS
            check(math.isclose(sum(saved.values()), delta, abs_tol=1e-6), "tail components disagree")
            pairs.append(dict(saved_ms=delta, parts_ms=saved))
        result[name] = pairs
    return result


def summarize(runs, reports, plan):
    result = {kind: paced.comparison(reports, "b", kind) for kind in ("partial", "final")}
    result["peak_delta_mib"] = [round(reports["b"+t]["peak_mib"]-reports["a"+t]["peak_mib"], 2)
                                for t in "12"]
    result["at_p95"] = {kind: paced.boundary_components(runs, reports, kind)
                        for kind in ("partial", "final")}
    result["service_by_group"] = paced.service_groups(runs, "b", stages=True)
    finals = tails(runs, sorted(plan["expected"]))
    groups = {"short": plan["short"], "long": sorted(set(finals)-set(plan["short"])),
              "previously_slower": plan["slower"]}
    result["tails"] = finals
    result["groups"] = {}
    for key, names in groups.items():
        stats = []
        for index in range(2):
            pairs = [finals[name][index] for name in names]
            parts = {k: sum(pair["parts_ms"][k] for pair in pairs) for k in pairs[0]["parts_ms"]}
            stats.append(dict(events=len(names), saved_ms=sum(pair["saved_ms"] for pair in pairs),
                              slower=sum(pair["saved_ms"] < 0 for pair in pairs), parts_ms=parts))
        result["groups"][key] = stats
    return dict(runs=reports, comparison=result)


def analyze(reference, directory, plan):
    check(plan["reference"] == hashlib.sha256(reference).hexdigest(), "reference mismatch")
    card = json.loads(reference)
    check(plan["revision"] == card["revision"] and set(plan["expected"]) == set(card["cases"])
          and plan["short"] == sorted(k for k, v in plan["expected"].items() if v[-1]["steps"] <= 8)
          and len(plan["short"]) == 20 and tuple(plan["slower"]) == D130_SLOWER
          and set(plan["slower"]) <= set(plan["short"]), "invalid fixed groups")
    previous_end = 0
    results = {}
    for offset in OFFSETS:
        folder = directory / f"offset-{offset}"
        check({p.stem for p in folder.glob("*.jsonl")} == set(ORDER), "incomplete or extra D131 passes")
        runs, reports = {}, {}
        for tag in ORDER:
            runs[tag], reports[tag], previous_end = verify(folder/f"{tag}.jsonl", plan, card,
                                                            offset, tag, previous_end)
        results[str(offset)] = summarize(runs, reports, plan)
    passed = all(r["comparison"][k]["passed"] for r in results.values() for k in ("partial", "final"))
    return dict(reference=plan["reference"], revision=plan["revision"], device=plan["device"],
                corpus=plan["corpus"], offsets=results, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", type=Path, nargs=3, metavar=("BASELINE", "PREVIOUS", "CORPUS"))
    mode.add_argument("--plan", type=Path, help="frozen D130 groups and choice digests")
    parser.add_argument("path", type=Path, nargs="?", help="single run JSONL or both playback directories' parent")
    args = parser.parse_args()
    reference = args.reference.read_bytes()
    if args.freeze:
        return freeze(reference, *args.freeze)
    if args.path is None:
        parser.error("--plan requires a log or directory")
    plan = json.loads(args.plan.read_bytes())
    if args.path.is_dir():
        return analyze(reference, args.path, plan)
    check(plan["reference"] == hashlib.sha256(reference).hexdigest(), "reference mismatch")
    offset = next((i for i in OFFSETS if args.path.parent.name == f"offset-{i}"), None)
    check(offset is not None and args.path.stem in ORDER, "unexpected D131 path")
    return verify(args.path, plan, json.loads(reference), offset, args.path.stem)[1]


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
