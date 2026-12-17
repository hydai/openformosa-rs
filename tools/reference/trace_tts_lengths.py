"""Cross BlueMagpie noise sources and compute devices. Never use these runs for timings."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import patch
import wave

if __package__:
    from . import compare_demos as demo
    from .readme_torch import LINE, require
else:
    import compare_demos as demo
    from readme_torch import LINE, require


SEEDS = {"v1": (314159, 0, 42), "v2": (17, 0, 42)}
WIDTH = {"v1": 256, "v2": 192}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stopping(probs):
    require(all(math.isfinite(p) and 0 <= p <= 1 for p in probs), "invalid probability")
    # Upstream defaults: i > min_len (2), threshold 0.5, one consecutive hit.
    return next((i + 1 for i, p in enumerate(probs) if i > 2 and p >= 0.5), None)


def first_bin(cpu, mps):
    for step, (left, right) in enumerate(zip(cpu, mps)):
        for channel, (a, b) in enumerate(zip(left, right, strict=True)):
            if a != b:
                return step, channel
    return None


def write_audio(path, audio, rate):
    import numpy as np
    require(audio.ndim == 1 and np.isfinite(audio).all(), "invalid audio")
    pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype("<i2")
    with path.open("xb") as dest, wave.open(dest, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(pcm.tobytes())


class Probe:
    """Record the first conditioning and the discrete decisions downstream."""

    def v1(self, model):
        def condition(module, args, kwargs):
            if "mu" not in self.row:
                self.row["mu"] = digest(kwargs["mu"].cpu().numpy().tobytes())

        def latent(module, args, value):
            if "latent" not in self.row:
                self.row["latent"] = digest(value.cpu().numpy().tobytes())

        def before_rounding(module, args, value):
            if self.boundary and value.ndim == 2:
                self.raw.append((value.tanh() * model.fsq_layer.scale)[0].cpu().numpy())

        def quantized(module, args):
            x, = args
            if self.boundary and x.ndim == 2:
                self.codes.append(x[0].cpu().numpy())
                if self.override and len(self.codes) - 1 == self.override[0]:
                    _, channel, code = self.override
                    changed = x.clone()
                    changed[0, channel] = code
                    return (changed,)

        model.feat_decoder.register_forward_pre_hook(condition, with_kwargs=True)
        model.feat_decoder.register_forward_hook(latent)
        model.fsq_layer.in_proj.register_forward_hook(before_rounding)
        model.fsq_layer.out_proj.register_forward_pre_hook(quantized)

    def v2(self, model, watermark):
        require(not model.timing_flow, "expected deterministic TimingModel7")
        self.timer = model.tm

        def timing(module, args, value):
            b, = args
            if self.batch is None:
                self.batch = b
                self.row.update(phones=digest(b["ids"].cpu().numpy().tobytes()),
                                states=digest(b["states"].cpu().numpy().tobytes()),
                                voice=digest(b["spk"].cpu().numpy().tobytes()))
                self.durations = value[0, :, 0].float().exp().cpu().numpy()

        model.tm.register_forward_hook(timing)

    def capture(self, run, model, device, source, seed, override=None):
        import torch
        self.row = dict(model=model, device=device, source=source, seed=seed)
        self.override = override
        self.boundary = seed == 42 and source == "cpu"
        self.batch, self.codes, self.raw = None, [], []
        shape = (1, 64, 4) if model == "v1" else (1, 192)
        generator = torch.Generator(device=source).manual_seed(seed)
        original, noise = torch.randn, []

        def draw(*args, **kwargs):
            native = original(*args, **kwargs)
            if native.shape != shape or kwargs.get("generator") is None:
                return native
            require(native.dtype == torch.float32 and native.device.type == device
                    and kwargs["generator"].initial_seed() == seed, "unexpected generator")
            used = native
            if device != source:
                used = original(*args, **dict(kwargs, device=source, generator=generator)).to(device)
            noise.append(used)
            return used

        # A single request per isolated worker at a time. V2 Flow has a different
        # shape and uses its own generator. Never replace its acoustic noise.
        with patch.object(torch, "randn", draw):
            audio, info = run(seed, trace=True)
        if model == "v1":
            probs = info["stop_probs"]
            require(info["min_len"] == 2 and info["max_len"] == 160 and info["retry_count"] == 0
                    and info["stop_reason"] == "stop_hysteresis"
                    and stopping(probs) == len(probs) == info["generated_steps"] == len(noise)
                    and len(audio) == len(noise) * 7680, "unexpected V1 stopping")
            self.row.update(probs=probs)
        else:
            chunk, = info["chunks"]
            require(len(noise) == 1 and len(audio) == chunk["ticks"] * 160
                    and info["overflow_seconds"] == 0, "unexpected V2 timeline")
            self.row.update(ticks=chunk["ticks"], natural=chunk["natural_ticks"])
        data = torch.cat(noise).cpu().contiguous().numpy().tobytes()
        self.row.update(samples=len(audio), noise=digest(data), torch=torch.__version__)
        return self.row, data, audio


def boundary(probe, run, row, out):
    """Hold draws fixed at seed 42, change one quantized code or one timing input."""
    import numpy as np
    import torch
    model, source = row["model"], row["source"]
    path = out / f"{model}-42-{source}.npz"
    if model == "v1":
        if source != "cpu":
            return
        raw, codes = np.array(probe.raw), np.array(probe.codes)
        if row["device"] == "cpu":
            with path.open("xb") as f:
                np.savez(f, raw=raw, codes=codes)
            return
        with np.load(path) as cpu:
            index = first_bin(cpu["codes"], codes)
            if index is not None:
                i, j = index
                override = (i, j, float(cpu["codes"][index]))
                changed, draws, _ = probe.capture(run, model, "mps", source, 42, override)
                original = (out / "v1-42-mps-cpu.raw").read_bytes()
                check_prefix(draws, original)
                row["boundary"] = dict(step=i + 1, channel=j, cpu=float(cpu["raw"][index]),
                                       mps=float(raw[index]), corrected=changed["samples"])
    else:
        b, dur = probe.batch, probe.durations
        if row["device"] == "cpu":
            with path.open("xb") as f:
                np.savez(f, duration=dur, states=b["states"].cpu().numpy(), spk=b["spk"].cpu().numpy())
            return
        with np.load(path) as cpu, torch.inference_mode():
            diff = np.flatnonzero(np.rint(dur) != np.rint(cpu["duration"]))
            result = dict(positions=diff.tolist(), cpu=cpu["duration"][diff].tolist(),
                          mps=dur[diff].tolist())
            for key in ("states", "spk"):
                mixed = dict(b, **{key: torch.from_numpy(cpu[key]).to("mps")})
                other = probe.timer(mixed)[0, :, 0].float().exp().cpu().numpy()
                result[key] = other[diff].tolist()
                result[key + "_mismatches"] = int(np.sum(np.rint(other) != np.rint(cpu["duration"])))
            row["boundary"] = result


def capture(model, device, out):
    import torch
    import readme_torch

    require(torch.backends.mps.is_available(), "MPS required")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    probe = Probe()
    with torch.no_grad():
        run = getattr(readme_torch, model)(device, observer=probe)
        for seed in SEEDS[model]:
            for source in ("cpu", "mps"):
                row, data, audio = probe.capture(run, model, device, source, seed)
                stem = out / f"{model}-{seed}-{device}-{source}"
                with stem.with_suffix(".raw").open("xb") as f:
                    f.write(data)
                if seed == SEEDS[model][0]:
                    write_audio(stem.with_suffix(".wav"), audio, 48000 if model == "v1" else 16000)
                if seed == 42:
                    boundary(probe, run, row, out)
                with stem.with_suffix(".json").open("x") as f:
                    json.dump(row, f, allow_nan=False)
                print(model, device, source, seed, row["samples"], file=sys.stderr, flush=True)


def check_prefix(a, b):
    # V1 stops drawing at the first eligible hit, so only compare shared steps.
    shared = min(len(a), len(b))
    require(shared > 0 and a[:shared] == b[:shared], "noise differs before natural stop")


def check_draws(rows, width, expected):
    require(len(expected) == 4 * width * len(rows) and rows, "missing or extra draw")
    native = bytearray()
    for i, row in enumerate(rows):
        block = expected[i * width * 4:(i + 1) * width * 4]
        require(row["row"] == i and row["used"] == digest(block), "incorrect noise injection")
        native.extend(struct.pack(f"<{width}f", *row["native"]))
    return native


def compare(model, seed, out, binary, env):
    voices = {}
    for source in ("cpu", "mps"):
        paths = [out / f"{model}-{seed}-{device}-{source}" for device in ("cpu", "mps")]
        cpu, gpu = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
        a, b = [p.with_suffix(".raw").read_bytes() for p in paths]
        require(cpu["noise"] == digest(a) and gpu["noise"] == digest(b), "draw hash mismatch")
        check_prefix(a, b)
        voices[source] = gpu
        name = "native" if source == "cpu" else "mps"
        dest = out / f"{model}-{seed}-rust-{name}"
        run_env = env.copy()
        if source == "mps":
            run_env["OF_REPLAY_NORMAL"] = str(paths[1].with_suffix(".raw"))
        args = (["tts", "--model", ".local/magpie-fp32"] if model == "v1"
                else ["tts-v2", "--assets", ".local"])
        result = subprocess.run([binary, *args, "--device", "auto", "--text", LINE,
                                 "--seed", str(seed), "--output", dest.with_suffix(".wav")],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=run_env)
        dest.with_suffix(".log").write_text(result.stderr)
        result.check_returncode()
        rust = json.loads(result.stdout)
        dest.with_suffix(".json").write_text(result.stdout)

        def traces(tag):
            return [json.loads(x[len(tag):]) for x in result.stderr.splitlines() if x.startswith(tag)]

        draws = traces("OF_DRAW ")
        count = len(draws) * WIDTH[model] * 4
        # A replay must consume the actual MPS capture. For native Rust, either
        # CPU draw series is valid over their verified common prefix.
        expected = b if source == "mps" or len(b) >= len(a) else a
        native = check_draws(draws, WIDTH[model], expected[:count])
        check_prefix(native, (out / f"{model}-{seed}-cpu-cpu.raw").read_bytes())
        require(rust["seed"] == seed and not rust.get("fallback"), "wrong seed or fallback")
        if model == "v1":
            chunk, = rust["chunks"]
            require(rust["tensor_ops"] and rust["flow_tile"] == "16x32"
                    and chunk["reason"] == "stop_hysteresis"
                    and stopping(chunk["stop_probabilities"]) == chunk["patches"] == len(draws)
                    and rust["samples"] == len(draws) * 7680, "unexpected Rust V1 route")
            probs = chunk["stop_probabilities"]
            detail = dict(stop=chunk["patches"], p18=probs[17] if len(probs) >= 18 else None)
        else:
            plans = traces("OF_PLAN ")
            require(len(draws) == 1 and rust["device"] == "tensor" and rust["watermark"] == "AudioSeal"
                    and rust["voice_backend"] == "cpu" and not (rust["pad"] or rust["overflow"])
                    and plans and all(p == plans[0] for p in plans), "unexpected Rust V2 route")
            p = plans[0]
            phones, pauses = sum(p["d"]), sum(p["p"])
            ticks = phones + pauses
            require(rust["samples"] == 160 * (ticks + ticks % 2)
                    and rust["timing"]["flow_frames"] == [rust["samples"] // 320], "V2 length")
            detail = dict(phones=phones, pauses=pauses, even_pad=ticks % 2)
        print(json.dumps(dict(model=model, seed=seed, draws=source, cpu=cpu["samples"],
                              mps=gpu["samples"], rust=rust["samples"],
                              boundary=gpu.get("boundary"), **detail)), flush=True)
    a, b = voices["cpu"], voices["mps"]
    if model == "v1":
        require(a["mu"] == b["mu"] and a["latent"] != b["latent"], "V1 condition or latent")
    else:
        require(a["states"] == b["states"] and a["phones"] == b["phones"]
                and a["voice"] != b["voice"], "V2 text or voice")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SEEDS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capture", choices=("cpu", "mps"), help=argparse.SUPPRESS)
    parser.add_argument("--binary", type=Path, help="isolated binary with tts_draws.patch")
    args = parser.parse_args()
    out, model = args.out.resolve(), args.model
    require(out.is_relative_to((demo.ROOT / ".local").resolve()), "use a new .local directory")
    if args.capture:
        capture(model, args.capture, out)
        return
    if not args.binary or not args.binary.is_file():
        parser.error("--binary requires the isolated binary")
    out.mkdir()
    env = dict(os.environ, RAYON_NUM_THREADS="4", OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4",
               HF_HUB_OFFLINE="1", PYTORCH_ENABLE_MPS_FALLBACK="0", PYTHONDONTWRITEBYTECODE="1",
               TQDM_DISABLE="1")
    env.pop("OF_REPLAY_NORMAL", None)
    for device in ("cpu", "mps"):
        cmd = demo.python_command(model)
        subprocess.run([*cmd, __file__, model, "--capture", device, "--out", out], env=env, check=True)
    for seed in SEEDS[model]:
        compare(model, seed, out, args.binary, env)


if __name__ == "__main__":
    main()
