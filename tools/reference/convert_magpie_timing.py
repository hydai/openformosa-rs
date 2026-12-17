"""Export the pinned V2 three-output timing regressor for the prior-only Rust path."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, require, verify_file
from convert_bluemagpie import save_json, write_tensors


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    name = "timing_speech.pt"
    verify_file(BUNDLE / name, PIN["files"][name])
    import torch

    torch.set_num_threads(4)
    ck = torch.load(BUNDLE / name, map_location="cpu", weights_only=True)
    sd = ck["ema"]
    require(
        ck["config"] == {"d": 384, "layers": 6, "heads": 6}
        and ck["step"] == 12000
        and "x_in.weight" not in sd
        and tuple(sd["phone.weight"].shape) == (317, 384)
        and tuple(sd["out.1.weight"].shape) == (3, 384),
        "unexpected timing model",
    )
    weights = {}
    for k, v in sd.items():
        if k.startswith(("style_in.", "tempo_in.")):
            continue
        require(v.dtype == torch.float32 and torch.isfinite(v).all(), k)
        # Leave Q,K,V stacked in the leading dimension. Match the ordinary linear naming.
        weights[k.replace(".in_proj_", ".in_proj.")] = v
    args.out.mkdir(exist_ok=False)
    timing = write_tensors(args.out / "timing.safetensors", weights)
    doc = {
        "revision": PIN["revision"],
        "source": PIN["files"][name]["sha256"],
        "config": ck["config"],
        "step": ck["step"],
        "timing": timing,
    }
    pin = ROOT / "references/bluemagpie-v2-timing.json"
    if pin.exists():
        require(json.loads(pin.read_bytes()) == doc, "timing export changed")
    save_json(args.out / "export.json", doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
