"""Derive D134 per-minute samples and early/late comparisons from a completed trial."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

if __package__:
    from .reference import blackbear_profile as bp
else:
    from reference import blackbear_profile as bp


def require(ok, why):
    if not ok:
        raise ValueError(why)


def dist(ms):
    values = sorted(ms)
    if not values:
        return {"n": 0}
    return dict(n=len(values), **{
        f"p{p}": values[math.ceil(len(values)*p/100)-1] for p in (50, 95, 99)
    }, maximum=values[-1])


def delta(a, b):
    require(a["n"] and b["n"], "empty window")
    slowdown = b["p95"]/a["p95"] - 1
    loss = 1 - b["n"]/a["n"]
    return {"first": a, "last": b, "p95_change_pct": slowdown*100,
            "rate_change_pct": -loss*100,
            "p95_pass": b["p95"]*100 < a["p95"]*115, "rate_pass": b["n"]*100 > a["n"]*90}


def compare(points, seconds):
    """Half-open completion windows. The last in-flight request is checked separately."""
    require(seconds >= 1200, "short trial")
    first = dist(ms for at, ms in points if 0 <= at < 600)
    last = dist(ms for at, ms in points if seconds-600 <= at < seconds)
    return dict(delta(first, last), all=dist(ms for _, ms in points))


def instruments(samples):
    if not samples:
        return {"n": 0}
    fields = ("phys_mib", "rss_mib", "gpu_w", "gpu_c", "gpu_mhz", "cpu_c",
              "gpu_active", "pressure", "level", "swap_mib", "gpu_mib")
    return dict(n=len(samples), **{
        key: {"min": min(values), "median": median(values), "max": max(values),
              "mean": mean(values), "end": values[-1]}
        for key in fields if (values := [s[key] for s in samples])
    })


def bucket(points, length):
    bins = [[] for _ in range(math.ceil(length/60))]
    for at, value in points:
        if 0 <= at < length:
            bins[int(at//60)].append(value)
    return bins


def minute_rows(samples, start, seconds, streams):
    bins = {k: bucket(v, seconds) for k, v in streams.items()}
    for i, group in enumerate(bucket(((s["t"]-start, s) for s in samples), seconds)):
        period = min(60, seconds-60*i)
        yield {"minute": i+1, "seconds": period, "hardware": instruments(group),
               "streams": {k: dict(dist(b[i]), rate=len(b[i])/period)
                           for k, b in bins.items()}}


def run_window(out, kind, seconds, start, streams, samples):
    out["comparisons"].update({k: compare(v, seconds) for k, v in streams.items()})
    out["minutes"][kind] = list(minute_rows(samples, start, seconds, streams))


def paced(out, events, path, reference, baseline):
    raw = path.with_suffix(".events.jsonl")
    end = events["end"][0]
    require(hashlib.sha256(raw.read_bytes()).hexdigest() == end["events"]
            and hashlib.sha256(baseline.read_bytes()).hexdigest() == end["baseline"],
            "trace changed")
    checked = bp.analyze(reference.read_bytes(), [baseline, raw])
    require(checked["device"].startswith("metal:") and checked["tensor_ops"]
            and not checked["int8_mlp"], "wrong backend")
    head, *rows = map(json.loads, raw.read_text().splitlines())
    require(head["trial"] == "Soak" and len(rows) == 780, "incomplete soak")
    origin = rows[30]["base_ns"]
    measured = rows[30:]
    base = events["setup"][0]
    start = head["clock_unix_ns"]/1e9 - base["wall"] + base["t"] + origin/1e9
    # The media clock ends before delivery of the last EOF. Keep it in the overall
    # distribution and the deadline counts, outside the fixed completion windows.
    seconds = (rows[-1]["events"][-1]["due_ns"]-origin)/1e9
    streams = defaultdict(list)
    for row in measured:
        for i, e in enumerate(row["events"]):
            kind = "final" if i == len(row["events"])-1 else "partial"
            streams[kind].append(((e["end_ns"]-origin)/1e9, (e["end_ns"]-e["due_ns"])/1e6))
    run_window(out, "paced", seconds, start, streams, events["sample"])
    rounds = checked["runs"][-1]["rounds"]
    out["paced"] = dict(seconds=seconds, warmup_late=rounds[0]["partial"]["late"],
                        rounds=len(rounds)-1, peak_mib=end["peak_mib"],
                        late={k: sum(ms > 640 for _, ms in v) for k, v in streams.items()},
                        behind=max(r["pending_behind_max"] for r in rounds[1:]),
                        overall_behind=checked["runs"][-1]["continuous"]["pending_behind_max"],
                        steps=sum(r[k]["steps"] for r in rounds[1:] for k in streams))
    # Identical work: compare whole passes as a check against rotation of the clips.
    for k in streams:
        segments = []
        for batch in (measured[:120], measured[-120:]):
            es = [e for r in batch for e in
                  (r["events"][:-1] if k == "partial" else r["events"][-1:])]
            segments.append(dist((e["end_ns"]-e["due_ns"])/1e6 for e in es))
        out["paced"][k + "_matched"] = delta(*segments)


def lifetime(out, events):
    models = {"barbet", "flash", "sikadeer", "v2"}
    begin, end = events["begin"][0], events["end"][0]
    require(end["t"]-begin["t"] >= 28800, "less than eight hours")
    by_kind = {}
    streams = {}
    for key in ("empty", "resident", "recovered", "cancel", "disconnect"):
        require(len(events[key]) == 48, f"missing {key}")
    for k in ("empty", "resident", "recovered"):
        require([s["cycle"] for s in events[k]] == list(range(48)), f"cycle order {k}")
    for n, row in enumerate(events["resident"]):
        require(row["cache"]["loads"] == 4*(n+1)
                and set(row["cache"]["resident"]) == models, "reload count")
    require([(x["cycle"], x["step"]) for x in events["idle"]] ==
            [(i, j) for i in range(48) for j in range(1, 11)], "idle schedule")
    unloaded = events["idle"][9::10]
    require(all(not x["cache"]["resident"] and not x["cache"]["in_flight"]
                and not x["cache"]["pending"] for x in unloaded), "idle cache")
    require(end["cache"]["loads"] == 193 and end["cache"]["resident"] == ["flash"],
            "final recovery missing")
    states = {k: [s["phys_mib"] for s in v] for k, v in
              (("resident", events["resident"]), ("released", unloaded))}
    for key in ("reload", "warm_hit"):
        for name in sorted(models):
            rows = [r for r in events[key] if r["kind"] == name]
            require([s["cycle"] for s in rows] == list(range(48)), f"missing {name}")
            ms = [s["ms"] for s in rows]
            kind = key+"_"+name
            by_kind[kind] = dict(all=dist(ms), first_hour=dist(ms[:6]), last_hour=dist(ms[-6:]))
            streams[kind] = [(r["t"]-begin["t"], r["ms"]) for r in rows]
    wake = [r.get("wake") for r in [begin, *events["empty"], end]]
    out["lifetime"] = dict(cycles=len(unloaded), loads=end["cache"]["loads"],
                           wake_changes=sum(bool(a and b and a != b) for a,b in zip(wake,wake[1:])),
                           wake_readings=sum(map(bool, wake)), timings=by_kind, phys_mib=states,
                           final_ms=end["recovery_ms"],
                           cancel=dist(r["ms"] for r in events["cancel"]),
                           disconnect=dist(r["ms"] for r in events["disconnect"]))
    # The final cold Flash probe is checked separately after the eight-hour window.
    out["minutes"]["lifetime"] = list(minute_rows(events["sample"], begin["t"], 28800, streams))


def report(path, reference=None, baseline=None):
    events = defaultdict(list)
    previous = -1
    with path.open() as file:
        for line in file:
            item = json.loads(line)
            require(item["t"] >= previous, "out-of-order event")
            events[item["event"]].append(item)
            previous = item["t"]
    require(len(events["setup"]) == len(events["complete"]) == 1 and not events["failure"],
            "incomplete run")
    header = events["setup"][0]
    require(not header["smoke"], "smoke data is not a measurement")
    case = header["case"]
    samples = events["sample"]
    gaps = [b["t"]-a["t"] for a, b in zip(samples, samples[1:])]
    out = dict(case=case, duration=previous, mcp=header["mcp"], tool=header["tool"],
               clock_diff=events["complete"][0]["wall"]-header["wall"]-previous+header["t"],
               system=instruments(samples), max_sample_gap=max(gaps, default=None),
               unplugged=sum(s["plugged"] is False for s in samples),
               sampling_errors=len(events["sampling_error"])+len(events["sampling_stopped"]),
               minutes={}, comparisons={})
    if case == "paced":
        paced(out, events, path, reference, baseline)
    elif case == "lifetime":
        lifetime(out, events)
    else:
        require(case in ("single", "mixed"), "unknown trial")
        single = case == "single"
        names = ["barbet", "v2"] if single else ["mixed"]
        kinds = {"barbet", "v2"} if single else {"barbet", "long", "flash", "v2", "sikadeer"}
        for key in ("begin", "end"):
            require([p["kind"] for p in events[key]] == names, f"{key} mismatch")
        replies = defaultdict(list)
        for r in events["reply"]:
            replies[r["kind"]].append((r["at"], r["ms"]))
        require(set(replies) == kinds, "unexpected streams")
        for start, end in zip(events["begin"], events["end"], strict=True):
            kind = start["kind"]
            streams = {kind: replies[kind]} if single else replies
            secs = 1800 if single else 3600
            require(start["seconds"] == secs and end["t"]-start["t"] >= secs
                    and sum(map(len, streams.values())) == end["count"], "wrong duration or count")
            require(start["cache"]["loads"] == end["cache"]["loads"] == (2 if single else 4),
                    "load count changed")
            run_window(out, kind, secs, start["t"], streams, samples)
        if not single:
            out["solo"] = {k: dist(s["ms"] for s in events["solo"] if s["kind"] == k)
                           for k in replies}
            out["queue"] = {key: dist(s["cache"][key] for s in events["queue"])
                            for key in ("in_flight", "pending")}
            out["control"] = events["control"][0]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(".local/ice-speech/reference.json"))
    parser.add_argument("--baseline", type=Path, default=Path(".local/d114/baseline.jsonl"))
    args = parser.parse_args()
    print(json.dumps(report(args.trace, args.reference, args.baseline), allow_nan=False))
