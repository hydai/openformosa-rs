"""Verify D117 input, score, ID and caption parity. No raw prompts or audio needed."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

if __package__:
    from .blackbear_profile import STREAM_PROMPT_ROWS
    from .blackbear_stages import captions, check, read
else:
    from blackbear_profile import STREAM_PROMPT_ROWS
    from blackbear_stages import captions, check, read


def first_id(path):
    """D115 mixed-03. Compare each order against the same round's control drift."""
    with path.open(encoding="utf-8") as file:
        trials = [json.loads(line) for line in file]
    check(len(trials) == 32 and len({(t["device"], t["revision"]) for t in trials}) == 1,
          "incomplete or mixed trials")
    lengths = [32, 40, 48, 56, 64, 72, 80, 88, 96, 124, 132, 140, 148]
    result = {}
    for tensor, batch in ((False, trials[:16]), (True, trials[16:])):
        for i, trial in enumerate(batch):
            enabled = i % 4 in (1, 2)
            check(trial["tensor_ops"] is tensor and trial["turn"] == i and trial["reuse"] is enabled,
                  "wrong first-ID schedule")
            events = trial["events"]
            check([e["rows"] for e in events] == lengths, "wrong mixed-03 rows")
            for j, event in enumerate(events):
                check(event["reused"] == (18 + 8*j if enabled and j else 0)
                      and all(math.isfinite(event[k]) and event[k] > 0 for k in ("first_id_ms", "gpu_ms")),
                      "bad reuse or time")
        groups = {}
        for label, group in (("all", slice(None)), ("1-64", slice(5)),
                             ("65-128", slice(5, 10)), ("129+", slice(10, None))):
            times = [sum(e["first_id_ms"] for e in t["events"][group]) for t in batch]
            a, b, c, d = (times[i::4] for i in range(4))
            noise = median(abs(x-y) for x, y in zip(a, d))
            gains = [median(x-y for x, y in zip(control, variant))
                     for control, variant in ((a, b), (d, c))]
            groups[label] = dict(original_ms=median(a+d), candidate_ms=median(b+c),
                                 saved_ms=gains, repeat_ms=noise, passed=min(gains) > noise)
        result["tensor_ops" if tensor else "metal"] = groups
    return result


def prefill_tile_rows(tensor_ops):
    return 64 if tensor_ops else 16


def padded_rows(rows, tile):
    return (rows + tile - 1) // tile * tile


def compare_clip(base, candidate, tensor_ops, *, tile_prefix=False):
    check(base["name"] == candidate["name"] and base["ok"] is candidate["ok"] is True,
          "different clip or wrong final text")
    left, right = base["events"], candidate["events"]
    check(len(left) == len(right) >= 2, "missing events")
    tile = prefill_tile_rows(tensor_ops)
    counts = Counter(clips=1)
    previous = 0
    saved = False
    for i, (a, b) in enumerate(zip(left, right)):
        final = i == len(left) - 1
        check(a["final"] is b["final"] is final, "incorrect final boundary")
        for key in ("prompt", "rows", "suffix", "shared_audio", "common", "input", "first",
                    "ids", "steps", "partial", "committed", "encoder_tensor", "decoder_tensor"):
            check(a[key] == b[key], f'{base["name"]} event {i}: changed {key}')
        check(all((a[k] > 0) == tensor_ops for k in ("encoder_tensor", "decoder_tensor")),
              "wrong backend")
        check(a["shared_audio"] == previous and a["steps"] > 0, "wrong acoustic prefix or steps")
        n = a["prompt"] + a["rows"] + a["suffix"]
        keep = not final and (not tile_prefix or n >= tile)
        reused = a["common"] if saved and keep else 0
        if tile_prefix or "checkpointed" in a or "checkpointed" in b:
            check(a.get("checkpointed") is False and b.get("checkpointed") is keep,
                  "wrong checkpoint decision")
            counts.update(checkpoints=int(keep))
        saved = keep
        check(a["reused"] == 0 and b["reused"] == reused and
              a["prefill"]["rows"] == n and b["prefill"]["rows"] == n - reused > 0,
              "invalid prefill or reuse count")
        counts.update(events=1, steps=a["steps"])
        if final:
            check(a["common"] == 1, "unexpected final prompt overlap")
            counts.update(final_rows=n, final_common=a["common"], final_shared_audio=previous)
            continue
        check(a["prompt"] == STREAM_PROMPT_ROWS and a["rows"] == previous + 8
              and a["common"] == (a["prompt"] + previous if i else 0),
              "wrong incremental boundary")
        before = padded_rows(n, tile)
        after = padded_rows(n - reused, tile)
        counts.update(partials=1, hits=int(reused > 0), prompt_reused=a["prompt"] if reused else 0,
                      audio_reused=previous if reused else 0, rows=n, new_rows=n-reused, reused=reused,
                      padded_rows=before, padded_new_rows=after, smaller=int(after < before))
        previous = a["rows"]
    return counts


def compare(control, candidate, baseline=None):
    h, a = read(control)
    k, b = read(candidate)
    check(all(h[key] == k[key] for key in ("device", "revision", "tensor_ops"))
          and h["reuse_prefix"] is False and k["reuse_prefix"] is True, "wrong pair")
    tile_prefix = k.get("tile_prefix", False)
    check(h.get("tile_prefix", False) is False and isinstance(tile_prefix, bool)
          and (not tile_prefix or h["tensor_ops"] is True), "wrong tile policy")
    check(len(a) == len(b) == len({r["name"] for r in a}) == 30, "incomplete D114 corpus")
    if baseline:
        header, paced = read(baseline)
        check(header["trial"] == "Paced" and not header.get("reuse_prefix")
              and header["revision"] == h["revision"] and len(paced) == 120
              and all(r["ok"] for r in paced)
              and all(captions(paced[i:i+30]) == captions(a) for i in range(0, 120, 30)),
              "different paced baseline")
    total = Counter()
    groups = {}
    for base, variant in zip(a, b):
        counts = compare_clip(base, variant, h["tensor_ops"], tile_prefix=tile_prefix)
        total.update(counts)
        groups.setdefault(base["name"].rpartition("-")[0], Counter()).update(counts)
    check((total["events"], total["steps"]) == (240, 2009), "unexpected D114 workload")
    return dict(device=h["device"], tensor_ops=h["tensor_ops"], counts=total, groups=groups,
                checked_paced=baseline is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="one first-ID report or a control and candidate pair")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if len(args.logs) == 1 and not args.baseline:
        result = first_id(args.logs[0])
    elif len(args.logs) == 2:
        result = compare(*args.logs, baseline=args.baseline)
    else:
        parser.error("provide a first-ID report or a pair of diagnostic logs")
    print(json.dumps(result, indent=2, allow_nan=False))
