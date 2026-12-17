"""Offline FP32 conversion of the pinned V1 snapshot. No checkpoint code is executed."""

import json
import shutil
import struct
import sys
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v1 import (
    MODEL,
    PIN,
    ROOT,
    digest,
    require,
    research_voice,
    save_json,
    verify,
)


def write_tensors(path, tensors):
    """Canonical, sorted F32 safetensors. Write in place one tensor at a time."""
    header, offset = {}, 0
    for name, v in sorted(tensors.items()):
        size = v.numel() * 4
        header[name] = {
            "dtype": "F32",
            "shape": list(v.shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    meta = json.dumps(header, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 8)
    with path.open("xb") as f:
        f.write(struct.pack("<Q", len(meta)))
        f.write(meta)
        for name in header:
            v = tensors[name]
            f.write(memoryview(v.reshape(-1).contiguous().numpy()).cast("B"))
    return {
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "tensors": len(header),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--research-speaker-b",
        action="store_true",
        help="export a separate research-only vector, see upstream NOTICE",
    )
    args = parser.parse_args()
    require(sys.byteorder == "little", "little endian host required")
    require(not args.out.exists(), "use a new directory")
    verify(args.model, args.research_speaker_b)
    import torch

    torch.set_num_threads(2)

    def load(name):
        return torch.load(
            args.model / name, map_location="cpu", weights_only=True, mmap=True
        )

    core, vae = load("pytorch_model.bin"), load("audiovae.pth")
    require(len(core) == 733 and len(vae) == 312, "unexpected state dict")
    require(
        vae["decoder.sr_bin_boundaries"].tolist() == [20000, 30000, 40000],
        "sample rate bins",
    )
    target = dict(core)
    # Keep only the inference half of the codec. Preserve g/v for exact,
    # reproducible conversion. The native loader computes weight normalization.
    for name, v in vae.items():
        if name.startswith("decoder.") and name != "decoder.sr_bin_boundaries":
            target["vae." + name[8:]] = v
    for name, v in target.items():
        require(v.dtype == torch.float32 and torch.isfinite(v).all().item(), name)
    args.out.mkdir(parents=True)
    files = {"model.safetensors": write_tensors(args.out / "model.safetensors", target)}
    for name in ["config.json", "tokenizer.json"]:
        shutil.copyfile(args.model / name, args.out / name)
        files[name] = {k: PIN["files"][name][k] for k in ("bytes", "sha256")}
    if args.research_speaker_b:
        voice = research_voice(args.model)
        p = args.out / "research-speaker-b.f32"
        voice.numpy().tofile(p)
        files[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": digest(p),
            "usage": "research-only",
        }
    report = {"revision": PIN["revision"], "format": 1, "files": files}
    pin = ROOT / "references/bluemagpie-export.json"
    if pin.exists():
        known = json.loads(pin.read_bytes())
        require(
            known["revision"] == report["revision"]
            and all(v == known["files"][k] for k, v in files.items()),
            "unexpected export",
        )
    save_json(args.out / "export.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
