"""Freeze the pinned 16 kHz AudioSeal generator for BlueMagpie V2, without a selectable payload."""

import json
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, require, verify_file
from convert_bluemagpie import save_json, write_tensors

SEAL = ROOT / ".local/magpie-v2-seal"
EXPORT = ROOT / "references/bluemagpie-v2-seal.json"
MODEL_ID = 0xB202
BITS = [int(x) for x in f"{MODEL_ID:016b}"]
SOURCE = "watermark/generator.pth"
PARAMETERS = 14_675_873
DETECTOR = {
    "model": "facebook/audioseal",
    "revision": "3c19eba53390776cf2cc9ed5f6c9ac67ce72ecba",
    "file": "detector_base.pth",
    "bytes": 34667641,
    "sha256": "8a78e8a83584113523e161fc599fcab10fd0e94c04d2eb9d2fa1e9ec91ab69d9",
}


def export(gen):
    import torch
    from torch import nn

    require(
        gen.normalizer is None
        and gen.frame_size == 320
        and sum(p.numel() for p in gen.parameters()) == PARAMETERS,
        "generator topology",
    )
    hidden = gen.msg_processor(
        torch.zeros(1, 128, 1), torch.tensor([BITS], dtype=torch.int32)
    )
    tensors = {"message": hidden.reshape(128)}
    for group, stack in (("enc", gen.encoder.model), ("dec", gen.decoder.model)):
        require(len(stack) == 16, "wrong SEANet")
        for key, m in stack.named_modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                layer = key.split(".conv")[0]
                prefix = f"{group}.{layer}"
                # Keep transposed convolutions in the original input-major order.
                tensors[prefix + ".weight"] = m.weight
                tensors[prefix + ".bias"] = m.bias
            if isinstance(m, nn.LSTM):
                require(
                    m.num_layers == 2 and m.hidden_size == 512 and not m.bidirectional,
                    "unexpected LSTM",
                )
                for name, v in m.state_dict().items():
                    tensors[f"{group}.{name}"] = v
    require(
        len(tensors) == 73
        and all(
            t.dtype == torch.float32 and torch.isfinite(t).all()
            for t in tensors.values()
        ),
        "invalid AudioSeal export",
    )
    return tensors


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    verify_file(BUNDLE / SOURCE, PIN["files"][SOURCE])
    require(version("audioseal") == "0.2.1", "unsupported AudioSeal version")
    import torch
    from audioseal import AudioSeal

    torch.set_num_threads(4)
    gen = AudioSeal.load_generator(str(BUNDLE / SOURCE), nbits=16).eval()
    with torch.no_grad():
        tensors = export(gen)
        args.out.mkdir(exist_ok=False)
        doc = {
            "revision": PIN["revision"],
            "source": PIN["files"][SOURCE]["sha256"],
            "audioseal": version("audioseal"),
            "bits": BITS,
            "sample_rate": 16000,
            "frame_size": 320,
            "detector": DETECTOR,
            "seal": write_tensors(args.out / "seal.safetensors", tensors),
        }
    if EXPORT.exists():
        require(json.loads(EXPORT.read_bytes()) == doc, "changed generator export")
    save_json(args.out / "export.json", doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
