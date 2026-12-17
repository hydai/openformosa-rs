"""Freeze only the seed-independent part of the released, unstyled V2 prior."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, require, verify_file
from convert_bluemagpie import save_json, write_tensors

STEPS = 32
VOICE = ROOT / ".local/magpie-v2-voice"


def export(checkpoint):
    import math

    import torch
    from torch.nn import functional as F

    state = checkpoint["ema"]
    require(
        checkpoint["config"] == {"width": 1024, "depth": 8}
        and checkpoint["step"] == 20000
        and len(state) == 81
        and all(
            t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values()
        ),
        "unexpected prior release",
    )

    def linear(x, key):
        return F.linear(x, state[key + ".weight"], state[key + ".bias"])

    # Condition each step individually. Batched SGEMM changes FP32 accumulation order.
    freq = torch.exp(torch.arange(32) * (-math.log(1000.0) / 31))
    schedule = []
    for step in range(STEPS):
        phase = torch.full((1, 1), step / STEPS) * 1000 * freq[None]
        time = torch.cat([phase.sin(), phase.cos()], -1)
        g = linear(F.silu(linear(time, "time.0")), "time.2") + state["null"]
        schedule.extend(linear(g, f"blocks.{i}.c") for i in range(8))
    out = {
        key: t
        for key, t in state.items()
        if key.startswith(("inp.", "out.", "blocks.")) and ".c." not in key
    }
    out["schedule"] = torch.cat(schedule).reshape(STEPS, 8, 2, 1024)
    require(
        len(out) == 55 and torch.isfinite(out["schedule"]).all(), "invalid schedule"
    )
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    name = "voice_prior.pt"
    verify_file(BUNDLE / name, PIN["files"][name])
    import torch

    torch.set_num_threads(4)
    checkpoint = torch.load(BUNDLE / name, map_location="cpu", weights_only=True)
    with torch.inference_mode():
        weights = export(checkpoint)
    args.out.mkdir(exist_ok=False)
    doc = {
        "revision": PIN["revision"],
        "source": PIN["files"][name]["sha256"],
        "config": checkpoint["config"],
        "step": checkpoint["step"],
        "steps": STEPS,
        "description": None,
        "temperature": 0.6,
        "voice": write_tensors(args.out / "voice.safetensors", weights),
    }
    pin = ROOT / "references/bluemagpie-v2-voice.json"
    if pin.exists():
        require(json.loads(pin.read_bytes()) == doc, "voice export changed")
    save_json(args.out / "export.json", doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
