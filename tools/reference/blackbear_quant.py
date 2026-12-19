"""D116. Verify quantized MLP diagnostics, separating matched replays from quality changes."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .blackbear_stages import check, read
else:
    from blackbear_stages import check, read


def fixed(rows, candidate):
    check(len(rows) == 32, "incomplete fixed cases")
    result = {}
    for bit, (kind, steps) in enumerate((("partial", 14), ("final", 35))):
        trials = rows[bit::2]
        matches = True
        for n, trial in enumerate(trials):
            turn, slot = divmod(n, 4)
            expected = ("Control", candidate, candidate, "Control")[slot]
            check((trial["round"], trial["slot"], trial["variant"], trial["event"])
                  == (turn, slot, expected, kind), "wrong replay order")
            check(all(math.isfinite(trial[k]) and trial[k] > 0
                      for k in ("decoder_ms", "token_gpu_ms")), "invalid replay time")
            same = trial["steps"] == steps and all(trial[k] == trials[0][k] for k in ("ids", "text"))
            check(same or expected != "Control", "unstable FP32 replay")
            matches &= same
        if not matches:
            result[kind] = {"matched": False, "passed": False}
            continue
        a, b, c, d = (trials[i::4] for i in range(4))
        metric = "decoder_ms"
        noise = median(abs(x[metric] - y[metric]) for x, y in zip(a, d))
        gains = [median(x[metric] - y[metric] for x, y in zip(base, variant))
                 for base, variant in ((a, b), (d, c))]
        stats = {"matched": True, "repeat_ms": noise, "saved_ms": gains,
                 "passed": min(gains) > noise}
        for key in (metric, "token_gpu_ms"):
            stats[key] = [median(x[key] for x in batch) for batch in (a + d, b + c)]
        result[kind] = stats
    return result


def corpus(rows, candidate):
    check(len(rows) == 60, "incomplete paired clips")
    seen, differences = set(), []
    groups = defaultdict(Counter)
    totals = Counter()
    for i in range(30):
        x, y = rows[2*i:2*i+2]
        a, b = (y, x) if i % 2 else (x, y)
        name = a["name"]
        check(a["variant"] == "Control" and b["variant"] == candidate
              and name == b["name"] and name not in seen and a["ok"] is True, "bad clip pair")
        seen.add(name)
        check(len(a["events"]) == len(b["events"]) > 0, "changed event count")
        counts = Counter(clips=1)
        same_prefix = True
        for index, (base, variant) in enumerate(zip(a["events"], b["events"])):
            final = index == len(a["events"])-1
            check(base["final"] is final and variant["final"] is final
                  and base["rows"] == variant["rows"] > 0, "different audio or terminal event")
            check(all(event["steps"] > 0 and math.isfinite(event["host_ms"])
                      and event["host_ms"] > 0 for event in (base, variant)), "invalid event")
            counts.update(events=1, fp32_steps=base["steps"], candidate_steps=variant["steps"])
            changed = [k for k in ("first", "ids", "steps", "partial", "committed")
                       if base[k] != variant[k]]
            # The previous confirmed text may alter the next partial's prefix.
            # The final prompt always starts from scratch.
            if final or same_prefix:
                check("first" not in changed, "different FP32 prefill for identical input")
            same_prefix = "committed" not in changed
            if changed:
                counts.update(changed)
                counts["changed_events"] += 1
                counts["changed_finals"] += int(final and "committed" in changed)
                differences.append([name, index, changed])
            if final:
                check(b["ok"] is ("committed" not in changed), "inconsistent final")
        counts["changed_clips"] = int(bool(counts["changed_events"]))
        totals.update(counts)
        groups[name.rpartition("-")[0]].update(counts)
    check(totals["events"] == 240 and totals["fp32_steps"] == 2009, "unexpected D114 workload")
    return {"totals": totals, "groups": groups, "differences": differences,
            "passed": not differences}


def summarize(path):
    header, rows = read(path)
    pack = header["pack"]
    group = pack["group"]
    candidate = pack.get("variant", "Int8")
    check(header["tensor_ops"] is True and
          (candidate, group) in (("Int8", 32), ("Int8", 128), ("Int4", 32)),
          "wrong backend or group")
    n = 87 * 1536 * 5120
    codes = n if candidate == "Int8" else n // 2
    check(pack["original_mlp_bytes"] == n * 4 and pack["extra_bytes"] == codes + 4 * (n // group),
          "unexpected matrix allocation")
    check(len(header["expand_gpu_ms"]) == 5 and all(math.isfinite(x) and x > 0 for x in
          [*header["expand_gpu_ms"], pack["gpu_ms"], pack["host_ms"]]), "invalid packing time")
    screen = fixed(rows[:32], candidate)
    quality = corpus(rows[32:], candidate)
    return {"pack": pack, "device": header["device"], "revision": header["revision"],
            "expand_gpu_ms": median(header["expand_gpu_ms"]),
            "extra_mib": (header["after_bytes"] - header["before_bytes"]) / 2**20,
            "max_sampled_mib": max(r["memory_bytes"] for r in rows[32:]) / 2**20,
            "fixed": screen, "corpus": quality,
            "passed": quality["passed"] and all(v["passed"] for v in screen.values())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.report), indent=2, allow_nan=False))
