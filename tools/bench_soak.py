"""M5 Max endurance trials. Run from the repo root. See D134 for the protocol."""

import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

if __package__:
    from . import bench_shared as mcp
else:
    import bench_shared as mcp

NOW = time.monotonic
MIB = 1024 ** 2
WORK, REF = mcp.demos()
DEMOS = dict(zip(mcp.MODELS, zip(WORK, REF), strict=True))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Log:
    """Small, line-buffered records without response bodies or PCM."""

    def __init__(self, file):
        self.file = file
        self.lock = threading.Lock()
        self.start = NOW()

    def __call__(self, event, **kwargs):
        with self.lock:
            item = dict(event=event, t=round(NOW() - self.start, 6), **kwargs)
            self.file.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


class Usage(ctypes.Structure):
    # sys/resource.h, rusage_info_v0. The UUID precedes ten uint64_t fields.
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user", "system", "idle", "interrupts", "pageins", "wired", "rss",
            "footprint", "start", "exit")
    ]


def memory(pid):
    usage = Usage()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if lib.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return dict(phys_mib=round(usage.footprint / MIB, 3), rss_mib=round(usage.rss / MIB, 3))


def telemetry(row):
    ram, thermal = row["memory"], row["temp"]
    return dict(gpu_mhz=row["gpu_freq_mhz"], gpu_w=row["gpu_power"],
                gpu_active=row["gpu_active_ratio"], gpu_c=thermal["gpu_temp_avg"],
                cpu_c=thermal["cpu_temp_avg"], system_w=row.get("sys_power"),
                pressure=ram["pressure_percent"], level=ram["pressure_level"],
                swap_mib=ram["swap_usage"] / MIB, gpu_mib=row["gpu_mem_in_use"] / MIB,
                plugged=row.get("battery_plugged"))


@contextmanager
def observe(log, pid, interval=5000):
    """System-wide macmon samples plus process-only physical footprint and RSS."""
    log("monitor", pid=pid, interval_ms=interval, wall=time.time(), **memory(pid))
    with subprocess.Popen(["macmon", "pipe", "-i", str(interval)], text=True,
                          stdout=subprocess.PIPE) as proc:
        stopped = threading.Event()

        def collect():
            try:
                for line in proc.stdout:
                    if stopped.is_set():
                        break
                    log("sample", wall=time.time(), **memory(pid), **telemetry(json.loads(line)))
            except (ValueError, KeyError, OSError) as e:
                if not stopped.is_set():
                    log("sampling_error", error=str(e))
            finally:
                if not stopped.is_set():
                    log("sampling_stopped", wall=time.time())

        worker = threading.Thread(target=collect, daemon=True)
        worker.start()
        try:
            yield
        finally:
            stopped.set()
            proc.terminate()
            worker.join(timeout=10)
            if worker.is_alive():
                proc.kill()
                worker.join(timeout=5)


def check(model, data, expected, hit=True):
    require(data["model"] == model and "metal" in data["backend"].lower(), "wrong model/backend")
    require(data["cache_hit"] is hit, f"unexpected {model} cache state")
    if model == "v2":
        require(data["watermark"] == "AudioSeal" and data["sample_rate"] == 16000, "bad V2")
    require(data.get("sha256", data.get("text")) == expected, f"{model} output mismatch")


def request(client, model, spec, hit=True):
    query, expected = spec
    start = NOW()
    data = client.call(query)
    end = NOW()
    check(model, data, expected, hit)
    return start, end, data["backend"]


def warm(log, client, model, spec, count=4):
    for _ in range(count):
        a, b, backend = request(client, model, spec)
        log("warm", model=model, ms=(b-a)*1000, backend=backend)


def pump(log, client, jobs, start, seconds, stop):
    """One outstanding request per client, including the reply that crosses the deadline."""
    n = 0
    try:
        while not stop.is_set() and NOW() < start + seconds:
            key, model, spec = jobs[n % len(jobs)]
            a, b, _ = request(client, model, spec)
            log("reply", kind=key, at=round(b-start, 6), ms=round((b-a)*1000, 6))
            n += 1
    except BaseException:
        stop.set()
        raise
    return n


def single(log, smoke):
    seconds = 20 if smoke else 1800
    names = ["barbet", "v2"]
    with mcp.daemon(",".join(names), 1, "--idle-seconds", "7200", device="auto") as ([c], pid):
        with observe(log, pid):
            for model in names:
                spec = DEMOS[model]
                warm(log, c, model, spec)
                log("begin", kind=model, seconds=seconds, cache=c.cache(), **memory(pid))
                n = pump(log, c, [(model, model, spec)], NOW(), seconds, threading.Event())
                status = c.cache()
                require(status["loads"] == 2 and not status["pending"], "unexpected reload or backlog")
                log("end", kind=model, count=n, cache=status, **memory(pid))


def mixed(log, smoke):
    seconds = 30 if smoke else 3600
    names = ["barbet", "flash", "sikadeer", "v2"]
    with mcp.daemon(",".join(names), 5, "--parallelism", "4", device="auto") as (cs, pid):
        with observe(log, pid):
            # A separate control call pins the long output before timing starts.
            text = ("花蓮海線小旅行。上午九點在花蓮車站集合，右側是太平洋沿岸的列車。\n" * 16
                    + mcp.PROMPTS[0])
            long = ("generate_text", dict(prompt=text, max_new_tokens=64))
            ref = cs[0].call(long)
            require(ref["model"] == "barbet" and ref["text"] and ref["cache_hit"], "long control")
            log("control", prompt_chars=len(text), output_chars=len(ref["text"]),
                digest=hashlib.sha256(ref["text"].encode()).hexdigest())
            jobs = [[(name, name, DEMOS[name])] for name in names]
            jobs[0].append(("long", "barbet", (long, ref["text"])))
            for c, batch in zip(cs[:4], jobs, strict=True):
                for key, model, spec in batch:
                    warm(log, c, model, spec)
                    for _ in range(24 if not smoke else 2):
                        a, b, _ = request(c, model, spec)
                        log("solo", kind=key, ms=(b-a)*1000)
            stop = threading.Event()
            monitor = cs[4]
            with ThreadPoolExecutor(4) as pool:
                log("begin", kind="mixed", seconds=seconds, cache=monitor.cache(), **memory(pid))
                start = NOW()
                futures = [pool.submit(pump, log, c, batch, start, seconds, stop)
                           for c, batch in zip(cs[:4], jobs, strict=True)]
                try:
                    while not stop.wait(1) and NOW() < start + seconds:
                        log("queue", cache=monitor.cache())
                    counts = [f.result() for f in futures]
                finally:
                    stop.set()
            status = monitor.until(drained)
            require(status["loads"] == 4, "unexpected reload")
            log("end", kind="mixed", count=sum(counts), clients=counts, cache=status, **memory(pid))


def drained(status):
    return status["in_flight"] == 0 and status["pending"] == 0


def interrupt(log, c, monitor, disconnect):
    # Only the disposable bridge may be killed, never the server or the other clients.
    c.submit(mcp.prompt(2, 128))
    monitor.until(lambda s: s["in_flight"] == 1)
    start = NOW()
    if disconnect:
        c.proc.kill()
        c.proc.wait(timeout=10)
    else:
        c.send("notifications/cancelled", {"requestId": c.seq}, notify=True)
    status = monitor.until(drained)
    log("disconnect" if disconnect else "cancel", ms=(NOW()-start)*1000, cache=status)


def wake_time():
    # macOS reports a timeval. Do not retain the user's system log.
    stamp = subprocess.run(["sysctl", "-n", "kern.waketime"], capture_output=True, text=True)
    return stamp.stdout.strip() if stamp.returncode == 0 else None


def lifetime(log, smoke):
    names = ["barbet", "flash", "sikadeer", "v2"]
    cycles, period, idle = (2, 45, 10) if smoke else (48, 600, 300)
    with mcp.daemon(",".join(names), 2, "--batch-mode", "continuous",
                    "--idle-seconds", str(idle), preload=False, device="auto") as (cs, pid):
        client, monitor = cs
        with observe(log, pid, 5000 if smoke else 15000):
            log("begin", kind="lifetime", seconds=cycles * period, wake=wake_time())
            for cycle in range(cycles):
                start = NOW()
                status = monitor.cache()
                require(drained(status) and not status["resident"], "models still resident")
                log("empty", cycle=cycle, cache=status, wake=wake_time(), wall=time.time(), **memory(pid))
                for hit in [False, True]:
                    for model in names:
                        a, b, backend = request(client, model, DEMOS[model], hit)
                        log("warm_hit" if hit else "reload", cycle=cycle, kind=model,
                            ms=(b-a)*1000, backend=backend)
                status = monitor.until(drained)
                require(set(status["resident"]) == set(names)
                        and status["loads"] == (cycle+1)*len(names), "wrong loaded set")
                log("resident", cycle=cycle, cache=status, **memory(pid))
                interrupt(log, client, monitor, False)
                request(client, "barbet", DEMOS["barbet"])
                peer = mcp.Client(client.proc.args)
                try:
                    peer.initialize()
                    interrupt(log, peer, monitor, True)
                finally:
                    if peer.proc.poll() is None:
                        peer.proc.kill()
                        peer.proc.wait(timeout=10)
                    peer.proc.stdin.close()
                    peer.proc.stdout.close()
                with closing(mcp.Client(client.proc.args)) as new:
                    new.initialize()
                    request(new, "barbet", DEMOS["barbet"])
                log("recovered", cycle=cycle, cache=monitor.until(drained), **memory(pid))
                # list_models does not touch the inference workers' idle timers.
                for i in range(1, 11):
                    time.sleep(max(0, start + i*period/10 - NOW()))
                    status = monitor.cache()
                    log("idle", cycle=cycle, step=i, wall=time.time(), cache=status, **memory(pid))
                require(drained(status) and not status["resident"], "idle release failed")
            a, b, _ = request(client, "flash", DEMOS["flash"], False)
            log("end", kind="lifetime", wake=wake_time(), cache=monitor.until(drained),
                recovery_ms=(b-a)*1000, **memory(pid))


def paced(log, args):
    audio = args.speech
    raw = args.out.with_suffix(".events.jsonl")
    require(not raw.exists(), "raw file already present")
    trial = "paced-once" if args.smoke else "soak"
    cmd = [args.stream, "--model", ".local/blackbear-full-fb9e3fb", "--tensor-ops",
           "--audio", audio / "audio-check", "--reference", audio / "reference.json",
           "--trial", trial, "--output", raw]
    log("begin", kind="paced", stream=digest(args.stream), reference=digest(audio / "reference.json"))
    with subprocess.Popen(cmd) as proc:
        try:
            with observe(log, proc.pid):
                require(proc.wait(timeout=600 if args.smoke else 4500) == 0, "replay failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if __package__:
        from .reference import blackbear_profile
    else:
        from reference import blackbear_profile
    info = blackbear_profile.analyze((audio / "reference.json").read_bytes(), [args.baseline, raw])
    require(info["tensor_ops"] and not info["int8_mlp"], "expected FP32 TensorOps")
    log("end", kind="paced", events=digest(raw), baseline=digest(args.baseline),
        peak_mib=info["runs"][-1]["peak_mib"])


CASES = {"single": single, "mixed": mixed, "lifetime": lifetime, "paced": paced}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES.keys())
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mcp", type=Path, default=Path(mcp.BIN))
    parser.add_argument("--stream", type=Path, default=Path("target/release/examples/blackbear_stream"))
    parser.add_argument("--speech", type=Path, default=Path(".local/ice-speech"))
    parser.add_argument("--baseline", type=Path, default=Path(".local/d114/baseline.jsonl"))
    parser.add_argument("--smoke", action="store_true", help="Short plumbing check only")
    args = parser.parse_args()
    require(__debug__ and sys.platform == "darwin", "run on macOS with Python assertions enabled")
    require(args.out.resolve().is_relative_to(Path(".local").resolve()), "use a new file in .local")
    mcp.BIN = str(args.mcp)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", buffering=1) as f:
        log = Log(f)
        log("setup", case=args.case, smoke=args.smoke, wall=time.time(),
            system=platform.mac_ver()[0], mcp=digest(args.mcp), tool=digest(Path(__file__)))
        try:
            if args.case == "paced":
                paced(log, args)
            else:
                CASES[args.case](log, args.smoke)
        except BaseException as e:
            log("failure", error=type(e).__name__, wall=time.time())
            raise
        log("complete", wall=time.time())


if __name__ == "__main__":
    main()
