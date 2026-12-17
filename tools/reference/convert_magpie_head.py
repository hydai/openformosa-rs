"""Export the pinned V2 contextual number head to canonical FP32 safetensors."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, require, verify_file
from convert_bluemagpie import save_json, write_tensors

HEAD = ROOT / ".local/magpie-v2-head"
MANIFEST = ROOT / "references/bluemagpie-v2-head.json"
NAME = "number_reading_head.pt"
SHAPES = {
    "e.weight": (9, 32),
    "net.1.weight": (512, 6176),
    "net.1.bias": (512,),
    "net.4.weight": (2, 512),
    "net.4.bias": (2,),
    "mean": (6144,),
    "sd": (6144,),
}


def export(checkpoint):
    import torch

    require(set(checkpoint) == {"state", "mean", "sd"}, "invalid number checkpoint")
    require(
        set(checkpoint["state"]) == set(SHAPES) - {"mean", "sd"}, "invalid number state"
    )
    out = {**checkpoint["state"], "mean": checkpoint["mean"], "sd": checkpoint["sd"]}
    for name, value in out.items():
        require(
            value.dtype == torch.float32
            and tuple(value.shape) == SHAPES[name]
            and torch.isfinite(value).all(),
            "invalid number tensor " + name,
        )
    require((out["sd"] > 0).all(), "invalid number scale")
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify_file(BUNDLE / NAME, PIN["files"][NAME])
    import torch

    torch.set_num_threads(4)
    weights = export(torch.load(BUNDLE / NAME, map_location="cpu", weights_only=True))
    args.out.mkdir(mode=0o700, exist_ok=False)
    doc = {
        "revision": PIN["revision"],
        "source": PIN["files"][NAME]["sha256"],
        "head": write_tensors(args.out / "head.safetensors", weights),
    }
    if MANIFEST.exists():
        require(json.loads(MANIFEST.read_bytes()) == doc, "number export changed")
    save_json(args.out / "export.json", doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
