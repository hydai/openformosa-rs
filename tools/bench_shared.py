"""Exercise local Metal models through independent MCP stdio bridges. Run at repo root."""
import argparse
import base64
import hashlib
import json
import math
import select
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from pathlib import Path
from threading import Barrier

BIN = "target/release/openformosa-mcp"
DEMO = Path("docs/demos")
NOW = time.monotonic
SENTENCE = "早安，今天我們一起去花蓮看海。"
PROMPTS = ["搭上開往花蓮的火車，窗外的", "早安，", "台北的天氣", "Traveling by train"]
LIMITS = [12, 6, 9, 4]
FLASH = ("transcribe_audio", {"filename": "bluemagpie-v2.wav", "model": "flash"})
BLACKBEAR = (FLASH[0], dict(FLASH[1], model="blackbear"))


def prompt(index=0, limit=8):
    return "generate_text", {"prompt": PROMPTS[index], "max_new_tokens": limit}


class Client:
    """One bridge per agent. Intentionally reuse request IDs across agents."""

    def __init__(self, command):
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.seq = 0

    def close(self):
        try:
            self.proc.stdin.close()
            assert self.proc.wait(timeout=10) == 0
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()

    def send(self, method, params, notify=False):
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            self.seq += 1
            msg["id"] = self.seq
        self.proc.stdin.write(json.dumps(msg).encode() + b"\n")
        self.proc.stdin.flush()

    def read(self):
        if not select.select([self.proc.stdout], [], [], 120)[0]:
            raise TimeoutError("no reply from bridge")
        line = self.proc.stdout.readline()
        assert line, "bridge disconnected"
        reply = json.loads(line)
        assert reply.get("id") == self.seq and "result" in reply, str(reply)[:256]
        return reply["result"]

    def initialize(self):
        self.send("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                 "clientInfo": {"name": "shared-test", "version": "1"}})
        assert self.read()["serverInfo"]["name"] == "openformosa-mcp"
        self.send("notifications/initialized", {}, notify=True)

    def submit(self, request):
        name, args = request
        self.send("tools/call", {"name": name, "arguments": args})

    def result(self):
        result = self.read()
        assert not result.get("isError"), str(result)[:256]
        value = result["structuredContent"]
        if "model" in value:
            assert "metal" in value["backend"].lower(), value
        for item in result["content"]:
            if item["type"] == "audio":
                wav = base64.b64decode(item["data"], validate=True)
                value["sha256"] = hashlib.sha256(wav).hexdigest()
        return value

    def call(self, request):
        self.submit(request)
        return self.result()

    def cache(self):
        return self.call(("list_models", {}))["cache"]

    def until(self, predicate):
        deadline = NOW() + 10
        while True:
            status = self.cache()
            if predicate(status):
                return status
            assert NOW() < deadline, status
            time.sleep(.01)


@contextmanager
def daemon(models, clients, *flags, preload=True, device="metal"):
    with tempfile.TemporaryDirectory(dir=".local") as folder:
        path = Path(folder) / "m.sock"
        cmd = [BIN, "--models-dir", ".local", "--input-dir", DEMO,
               "--listen", path, "--device", device, "--models", models, *flags]
        if preload:
            cmd.extend(["--preload", models])
        start = NOW()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)
        try:
            while not path.is_socket():
                if proc.poll() is not None or NOW() - start > 180:
                    raise RuntimeError("daemon failed to start")
                time.sleep(.01)
            with ExitStack() as stack:
                group = []
                for _ in range(clients):
                    client = Client([BIN, "connect", path])
                    stack.callback(client.close)
                    client.initialize()
                    group.append(client)
                yield group, proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
        assert proc.returncode == 0 and not path.exists()


def rss(pid):
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)])) / 1024


def demos():
    requests = [FLASH, prompt(), BLACKBEAR, ("ocr_image", {"filename": "hualien.png"})]
    requests += [("synthesize_speech", {"text": SENTENCE, "model": m}) for m in ("v1", "v2")]
    expected = ["早安今天一起去花蓮看海", "景色，讓我想起小時候的回憶。", SENTENCE,
                "花蓮海線小旅行\n集合時間 上午九點\n集合地點 花蓮車站"]
    expected += [hashlib.sha256((DEMO / f"bluemagpie-{m}.wav").read_bytes()).hexdigest()
                 for m in ("v1", "v2")]
    return requests, expected


MODELS = ["flash", "barbet", "blackbear", "sikadeer", "v1", "v2"]


def footprint():
    results = {}
    requests, expected = demos()
    for model, request, ref in zip(MODELS, requests, expected, strict=True):
        with daemon(model, 1) as ([client], pid):
            before = rss(pid)
            data = client.call(request)
            assert data.get("text", data.get("sha256")) == ref
            results[model] = [client.cache()["reserved_mib"], before, rss(pid)]
    return results


def sharing():
    def run(clients, pid=None):
        for c in clients:
            c.submit(prompt())
        results = [c.result() for c in clients]
        assert all(d["text"] == "景色，讓我想起小時候的回憶。" for d in results)
        misses = sum(not d["cache_hit"] for d in results)
        loads = clients[0].cache()["loads"] if pid else sum(c.cache()["loads"] for c in clients)
        assert misses == loads == (1 if pid else 4)
        return dict(loads=loads, rss_mib=[rss(c.proc.pid) for c in clients],
                    daemon_mib=rss(pid) if pid else 0)

    with ExitStack() as stack:
        clients = []
        for _ in range(4):
            c = Client([BIN, "--models-dir", ".local", "--models", "barbet", "--device", "metal"])
            stack.callback(c.close)
            c.initialize()
            clients.append(c)
        separate = run(clients)
    with daemon("barbet", 4, preload=False) as (clients, pid):
        return dict(separate=separate, shared=run(clients, pid))


def six():
    requests, expected = demos()
    with daemon(",".join(MODELS), 6) as (clients, pid):
        before = rss(pid)
        for offset in (0, 1):
            # Two at a time so the four-place waiting queue never overflows.
            for i in range(0, 6, 2):
                pair = [clients[(j + offset) % 6] for j in (i, i + 1)]
                for j, c in enumerate(pair, i):
                    c.submit(requests[j])
                for j, c in enumerate(pair, i):
                    data = c.result()
                    assert data["cache_hit"] and data["model"] == MODELS[j], data
                    assert data.get("text", data.get("sha256")) == expected[j], data
                    if data["model"] == "v2":
                        assert data["watermark"] == "AudioSeal"
        status = clients[0].cache()
        assert status["loads"] == 6 and len(status["resident"]) == 6, status
        return dict(cache=status, rss_mib=[before, rss(pid)], matching_outputs=12)


def overlap():
    """Observe six distinct in-flight models without using a seventh inference slot."""
    requests, expected = demos()
    with daemon(",".join(MODELS), 7, "--parallelism", "6") as (clients, pid):
        monitor = clients.pop()
        # Occupy two workers with speech first. The other four clients can then
        # submit together without exceeding the global four-place waiting queue.
        for i in (4, 5):
            clients[i].submit(requests[i])
        monitor.until(lambda s: s["in_flight"] == 2)
        for i in (3, 2, 1, 0):
            clients[i].submit(requests[i])
        peak = 0
        deadline = NOW() + .25
        while peak < 6 and NOW() < deadline:
            peak = max(peak, monitor.cache()["in_flight"])
        for i, client in enumerate(clients):
            data = client.result()
            assert data["cache_hit"] and data["model"] == MODELS[i], data
            assert data.get("text", data.get("sha256")) == expected[i], data
        status = monitor.cache()
        assert status["loads"] == 6 and peak == 6, (peak, status)
        return dict(peak_in_flight=peak, matching_outputs=6, rss_mib=rss(pid))


def lifecycle():
    # Exactly enough for Flash plus one large model, independent of count limit.
    with daemon("flash,barbet,sikadeer", 3, "--budget-mib", "9984", preload=False) as (cs, _):
        a, b, monitor = cs
        for client in (a, b):
            client.submit(FLASH)
        first = [client.result() for client in (a, b)]
        assert sorted(r["cache_hit"] for r in first) == [False, True]
        assert all(r["text"] == "早安今天一起去花蓮看海" for r in first)
        assert monitor.cache()["loads"] == 1
        assert not a.call(prompt())["cache_hit"]
        assert b.call(FLASH)["cache_hit"]
        a.submit(("ocr_image", {"filename": "missing.png"}))
        assert a.read()["isError"] and monitor.cache()["loads"] == 2
        assert not a.call(("ocr_image", {"filename": "hualien.png"}))["cache_hit"]
        status = monitor.cache()
        assert status["loads"] == 3 and set(status["resident"]) == {"sikadeer", "flash"}, status
        assert b.call(FLASH)["cache_hit"]

    with daemon("flash,barbet", 1, "--idle-seconds", "1") as ([client], _):
        assert set(client.cache()["resident"]) == {"barbet", "flash"}
        client.until(lambda x: not x["resident"])
        assert not client.call(FLASH)["cache_hit"]
        assert client.cache()["loads"] == 3
    with daemon("flash", 1, "--budget-mib", "767", preload=False) as ([client], _):
        client.submit(FLASH)
        assert "budget" in client.read()["content"][0]["text"]
        assert client.cache()["loads"] == 0
    return {"lru": status, "idle_reload": True, "budget_rejection": True}


def isolation():
    with daemon("barbet,flash", 4, "--batch-mode", "continuous", "--max-resident", "1",
                "--batch-wait-ms", "10", preload=False) as (cs, _):
        a, b, waiter, monitor = cs
        # Warm up, then use different prompts with the same JSON-RPC id.
        reference = monitor.call(prompt(0, 32))["text"]
        a.submit(prompt(2, 128))
        b.submit(prompt(0, 32))
        assert a.seq == b.seq
        monitor.until(lambda status: status["in_flight"] == 2)
        waiter.submit(FLASH)
        blocked = monitor.until(lambda status: status["pending"] == 1)
        assert blocked["resident"] == ["barbet"]
        monitor.until(lambda s: s["packed_steps"] > 0)
        a.send("notifications/cancelled", {"requestId": a.seq}, notify=True)
        monitor.until(lambda s: s["in_flight"] == 1 and s["pending"] == 1)
        data = b.result()
        assert data["batch_peak"] == 2 and data["text"] == reference, data
        assert not waiter.result()["cache_hit"]
        # rmcp suppresses the cancelled reply. The next id must still work.
        status = a.cache()
        assert status["loads"] == 2 and status["resident"] == ["flash"], status
        return {"peak": data["batch_peak"], "blocked": blocked, "after": status}


def pressure():
    with daemon("barbet", 6) as (clients, _):
        active, *queued, monitor = clients
        active.submit(prompt(0, 128))
        monitor.until(lambda status: status["in_flight"] == 1)
        for client in queued:
            client.submit(prompt())
        full = monitor.until(lambda status: status["in_flight"] == 5)
        monitor.submit(prompt())
        assert "Queue full" in monitor.read()["content"][0]["text"]
        cancelled = queued.pop()
        cancelled.send("notifications/cancelled", {"requestId": cancelled.seq}, notify=True)
        assert active.result()["cache_hit"]
        for client in queued:
            assert client.result()["text"] == "景色，讓我想起小時候的回憶。"
        monitor.until(lambda status: status["in_flight"] == 0)
        assert cancelled.call(prompt())["cache_hit"]
        return {"active_and_queued": full["in_flight"], "recovered": True}


def trial(kind, setting, rounds):
    mixed = kind == "mixed"
    n = 2 if mixed else 4
    models = "flash,barbet" if mixed else "barbet"
    flags = ("--parallelism", setting) if mixed else ("--batch-mode", setting)
    barrier = Barrier(n, timeout=60)

    def stream(i, client, count):
        records = []
        for j in range(count):
            if mixed:
                request = [FLASH, prompt()][i]
                barrier.wait()
            else:
                request = prompt(i, LIMITS[(i + j) % n])
                if not j:
                    barrier.wait()
            start = NOW()
            data = client.call(request)
            stop = NOW()
            assert data["cache_hit"]
            records.append(dict(start=start, stop=stop, ms=(stop - start) * 1000,
                                digest=hashlib.sha256(data["text"].encode()).hexdigest(),
                                peak=data.get("batch_peak", 1), steps=data.get("batched_steps", 0),
                                refill=data.get("refilled", False)))
        return records

    with daemon(models, n, *flags) as (clients, _), ThreadPoolExecutor(n) as pool:
        def wave(count):
            jobs = [pool.submit(stream, i, c, count) for i, c in enumerate(clients)]
            return [r for job in jobs for r in job.result()]

        wave(1)
        rows = wave(rounds)
        status = clients[0].cache()
        assert status["loads"] == len(models.split(",")), status
        if not mixed and setting != "serial":
            assert any(r["steps"] > 0 for r in rows)
            assert any(r["refill"] for r in rows) == (setting == "continuous")
        elapsed = max(r["stop"] for r in rows) - min(r["start"] for r in rows)
        return dict(kind=kind, setting=setting, elapsed=elapsed, rows=rows)


def summary(runs):
    rows = [row for run in runs for row in run["rows"]]
    ms = sorted(r["ms"] for r in rows)
    count = len(ms)
    return dict(requests=count, requests_s=round(count / sum(r["elapsed"] for r in runs), 3),
                p50_ms=round(ms[math.ceil(.50 * count) - 1], 2),
                p95_ms=round(ms[math.ceil(.95 * count) - 1], 2),
                peak=max(r["peak"] for r in rows), batched_steps=sum(r["steps"] for r in rows),
                refills=sum(r["refill"] for r in rows))


def measure(kind, output):
    settings = ["1", "2"] if kind == "mixed" else ["serial", "dynamic", "continuous"]
    results = {k: [] for k in settings}
    reference = None
    for setting in settings + settings[::-1]:
        run = trial(kind, setting, 12 if kind == "mixed" else 6)
        digests = [r["digest"] for r in run["rows"]]
        if reference is None:
            reference = digests
        assert reference == digests, (kind, setting, "output mismatch")
        results[setting].append(run)
        print(kind, setting, summary([run]), flush=True)
        if output:
            output.write(json.dumps(run) + "\n")
            output.flush()
    return {k: summary(v) for k, v in results.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = {"footprint": footprint, "sharing": sharing, "lifecycle": lifecycle,
             "isolation": isolation, "pressure": pressure, "six": six, "overlap": overlap,
             "mixed": None, "text": None}
    parser.add_argument("--case", choices=[*cases, "all"], default="all")
    parser.add_argument("--raw", type=Path, help="Create a new JSONL file for local timing records")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions must be enabled")
    with ExitStack() as stack:
        out = stack.enter_context(args.raw.open("x")) if args.raw else None
        for kind, test in cases.items():
            if args.case in ("all", kind):
                result = {kind: test() if test else measure(kind, out)}
                print(json.dumps(result), flush=True)
                if out:
                    out.write(json.dumps(result) + "\n")
                    out.flush()


if __name__ == "__main__":
    main()
