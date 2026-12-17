"""Capture the pinned Flash PyTorch frontend and full-size synthetic encoder offline."""

import argparse
import hashlib
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
PIN = json.loads((ROOT / "references/blackbear-flash.json").read_bytes())
SOURCE = ROOT / ".local/blackbear-flash-asr"
SEED = 64024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_source():
    def git(*args):
        return subprocess.check_output(["git", "-C", SOURCE, *args], text=True).strip()

    if git("rev-parse", "HEAD") != PIN["commit"] or git(
        "status", "--porcelain", "--untracked-files=no"
    ):
        raise ValueError("wrong Flash source")
    for name, sha in PIN["source_sha256"].items():
        if digest((SOURCE / "src/blackbear_flash" / name).read_bytes()) != sha:
            raise ValueError(name)
    sys.path.insert(0, str(SOURCE / "src"))


def signal(size):
    # Use integer arithmetic for the same wideband input in Rust and Python.
    state = 1234
    values = []
    for _ in range(size):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        values.append((state >> 16) - 32768)
    return np.array(values, dtype="<i2")


def tensor(out, name, t):
    x = t.detach().cpu().contiguous().numpy().astype("<f4", copy=False)
    data = x.tobytes()
    (out / name).write_bytes(data)
    return {"shape": list(x.shape), "sha256": digest(data)}


def capture(out):
    check_source()
    from blackbear_flash import FlashConfig, FlashModel
    from blackbear_flash.api import BlackBearFlash, load_audio
    from blackbear_flash.model import frame_plan

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    cfg = FlashConfig()
    if cfg.to_dict() != PIN["model"]:
        raise ValueError("FlashConfig changed")
    model = FlashModel(cfg).eval().requires_grad_(False)
    # Synthetic prompt lengths exercise unequal instruction widths and both languages.
    model.prompts = {
        lang: torch.randn(length, cfg.conditioner_dim)
        for lang, length in [
            ("zh", 47),
            ("nan", 51),
            ("en", 48),
            ("ja", 48),
            ("hak", 48),
            ("auto", 48),
        ]
    }
    for i, layer in enumerate(model.stages[0]):
        layer.relative_slope.copy_(
            torch.linspace(-1.5, 1.5, cfg.attention_heads) + i / 4
        )
    state = model.flash_state_dict()
    path = out / "synthetic.safetensors"
    save_file(state, str(path))
    # Hash the tensors in sorted order, independent of safetensors header ordering.
    sha = hashlib.sha256()
    for key in sorted(state):
        sha.update(key.encode() + b"\0")
        sha.update(state[key].numpy().astype("<f4", copy=False).tobytes())
    fixture = {
        "kind": "synthetic-only",
        "commit": PIN["commit"],
        "seed": SEED,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "state_sha256": sha.hexdigest(),
        "tensors": len(state),
        "parameters": sum(p.numel() for p in model.parameters()),
        "frontend": [],
        "encoder": [],
    }
    fixture["window"] = tensor(out, "flash-hann.f32le", model.frontend.window)
    inputs = signal(16000 * 3 + 391)
    with wave.open(str(out / "noise.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(inputs.tobytes())
    fixture["wave_i16_sha256"] = digest(load_audio(inputs, 16000).tobytes())
    for n in [0, 1, 399, 400, 401, 10239, 10240, 10241, 20480, len(inputs)]:
        lengths = torch.tensor([n])
        plan = frame_plan(lengths, 16000, cfg)
        entry = {
            "samples": n,
            "n_out": plan.n_out.item(),
            "frames": plan.n_frames.item(),
            "ends": plan.rep_end[0].tolist(),
            "chunks": plan.chunk[0].tolist(),
        }
        if n:
            x = torch.from_numpy(inputs[:n]).float()[None] / 32768
            m, _ = model.frontend(x, lengths, 16000)
            y = model.frontend.resample(x, 16000, plan.n_out)[0, : plan.n_out.item()]
            entry["resampled"] = tensor(out, f"pcm-{n}.f32le", y)
            entry["mel"] = tensor(out, f"mel-{n}.f32le", m[0])
            entry["last_8"] = m[0, -1, -8:].tolist()
        fixture["frontend"].append(entry)
    for lang, n in [("zh", 10240), ("nan", 10241), ("en", 20480), ("zh", len(inputs))]:
        x = torch.from_numpy(inputs[:n]).float()[None] / 32768
        logits, lengths, chunks = model(
            x, torch.tensor([n]), 16000, [lang], return_chunks=True
        )
        frame_ids = logits[0, : lengths.item()].argmax(-1).tolist()
        ids, _ = BlackBearFlash._collapse(frame_ids)
        fixture["encoder"].append(
            {
                "language": lang,
                "samples": n,
                "chunks": chunks[0].tolist(),
                "frame_ids": frame_ids,
                "ids": ids,
                "logits": tensor(out, f"logits-{lang}-{n}.f32le", logits[0]),
            }
        )
    # Force the rolling buffer to drop history twice. Keep only ID digests.
    n = 30 * 10240 + 391
    x = torch.from_numpy(signal(n)).float()[None] / 32768
    logits, lengths, _ = model(x, torch.tensor([n]), 16000, ["hak"], return_chunks=True)
    frame_ids = logits[0, : lengths.item()].argmax(-1).tolist()
    ids, _ = BlackBearFlash._collapse(frame_ids)
    fixture["rolling"] = {
        "samples": n,
        "language": "hak",
        "frames": len(frame_ids),
        "frame_sha256": digest(np.array(frame_ids, dtype="<u4").tobytes()),
        "ctc_sha256": digest(np.array(ids, dtype="<u4").tobytes()),
    }
    (out / "fixture.json").write_text(json.dumps(fixture, indent=2) + "\n")
    print(out, sha.hexdigest(), fixture["parameters"], fixture["tensors"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    output = parser.parse_args().out
    output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        capture(output)
