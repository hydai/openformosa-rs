"""Convert the pinned local English lexicons and letter-to-phone weights without distributing them."""

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, SOURCE, digest, require, verify_file
from convert_bluemagpie import save_json, write_tensors

ENGLISH = ROOT / ".local/magpie-v2-english"
MANIFEST = ROOT / "references/bluemagpie-v2-english.json"
FILES = {
    "third_party/cmudict.dict": "models/cmudict.dict",
    "tables/extra.dict": "models/extra.dict",
    "tables/en_common.json": "models/en_common.json",
    "tables/g2p_words.json": "data/g2p_words.json",
    "tables/g2p_words_compound.json": "data/g2p_words_compound.json",
    "tables/g2p_lexicon.json": "models/g2p_lexicon.json",
    "g2p_en.pt": "models/g2p.pt",
}


def prepare():
    folder = SOURCE / "renderer-v6"
    for name, link in FILES.items():
        verify_file(BUNDLE / name, PIN["files"][name])
        require(
            (folder / link).resolve() == (BUNDLE / name).resolve(),
            "English source link " + link,
        )
    for name in ("english.py", "english_stress.py", "english_g2p.py", "g2p.py"):
        require(
            digest(folder / name) == PIN["source_sha256"]["renderer-v6/" + name],
            "English source " + name,
        )
    sys.path.insert(0, str(folder))


def lexicon(path):
    from english_g2p import PREFIX, Reader
    from english_stress import LETTERS1
    from g2p import CHARS, P2I, PHONES

    reader = Reader(model=False)
    require(
        "".join(CHARS[1:]) == "abcdefghijklmnopqrstuvwxyz'" and len(PHONES) == 57,
        "English vocabulary",
    )

    def ids(seq):
        return [P2I[p] for p in seq]

    def convert(data):
        return {k: ids(seq) for k, seq in data.items()}

    data = {
        "phones": PHONES,
        "spell": convert(LETTERS1),
        "prefix": convert(PREFIX),
        "dict": convert(reader.lex.raw),
        "extra": convert(reader.extra),
        "voted": convert(reader.voted),
        "common": reader.common,
        "table": {k: [ids(p) for p in v[:4]] for k, v in reader.table.items()},
    }
    path.write_bytes(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )
    return {
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "counts": {k: len(v) for k, v in data.items()},
    }


def export(path):
    import torch
    from g2p import Net

    torch.set_num_threads(4)
    state = torch.load(BUNDLE / "g2p_en.pt", map_location="cpu", weights_only=True)
    shapes = Net().state_dict()
    require(
        state.keys() == shapes.keys() and len(state) == 129,
        "unexpected English G2P state",
    )
    tensors = {}
    for key, value in state.items():
        require(
            value.dtype == torch.float32
            and value.shape == shapes[key].shape
            and torch.isfinite(value).all(),
            "invalid G2P tensor " + key,
        )
        if ".multihead_attn.in_proj_" in key:
            q, kv = value.split((256, 512))
            tensors[key.replace(".in_proj_", ".q.")] = q
            tensors[key.replace(".in_proj_", ".kv.")] = kv
        else:
            tensors[key.replace(".in_proj_", ".qkv.")] = value
    return write_tensors(path, tensors)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare()
    args.out.mkdir(mode=0o700, exist_ok=False)
    doc = {
        "revision": PIN["revision"],
        "commit": PIN["commit"],
        "sources": {k: PIN["files"][k]["sha256"] for k in FILES},
        "lexicon": lexicon(args.out / "lexicon.json"),
        "model": export(args.out / "g2p.safetensors"),
    }
    if MANIFEST.exists():
        require(json.loads(MANIFEST.read_bytes()) == doc, "English export changed")
    save_json(args.out / "export.json", doc)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
