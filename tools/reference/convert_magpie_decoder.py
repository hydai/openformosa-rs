"""Convert only the pinned V2 EMA semantic decoder to native FP32 safetensors."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, require, verify_file
from convert_bluemagpie import save_json, write_tensors


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    require(
        not args.out.exists() and sys.byteorder == "little",
        "new directory and little endian required",
    )
    name = "codec32_semantic_vae.pt"
    path = BUNDLE / name
    verify_file(path, PIN["files"][name])
    import torch

    torch.set_num_threads(4)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["args"]
    require(
        [cfg[k] for k in ["latent_dim", "dim", "inter", "n50", "n100", "window"]]
        == [32, 1024, 3072, 4, 12, "centered-past"],
        "unexpected semantic decoder",
    )
    weights = {
        k.removeprefix("decoder."): v
        for k, v in ck["G_ema"].items()
        if k.startswith("decoder.")
    }
    for k, v in weights.items():
        require(v.dtype == torch.float32 and torch.isfinite(v).all(), k)
    # Group the causal stem taps in time order. A stride-two convolution
    # transpose with a two-tap kernel is a projection to two adjacent rows.
    weights["stem.weight"] = weights["stem.weight"].transpose(1, 2).reshape(1024, 224)
    weights["up.weight"] = weights["up.weight"].permute(2, 1, 0).reshape(2048, 1024)
    require((weights["latent_std"] > 0).all(), "nonpositive scaling")
    args.out.mkdir(parents=True)
    info = write_tensors(args.out / "decoder.safetensors", weights)
    manifest = {
        "revision": PIN["revision"],
        "source": PIN["files"][name]["sha256"],
        "decoder": info,
    }
    pin = ROOT / "references/bluemagpie-v2-decoder.json"
    if pin.exists():
        require(json.loads(pin.read_bytes()) == manifest, "unexpected codec export")
    save_json(args.out / "export.json", manifest)
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
