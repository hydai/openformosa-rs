"""Build the pinned PKU lookup tables once, keeping vocabularies on the local machine."""

import json
import struct
import sys
from argparse import ArgumentParser
from array import array
from pathlib import Path

from bluemagpie_v2 import PIN, ROOT
from magpie_engine import digest, prepare, require

FEATURES = ROOT / ".local/magpie-v2-features"
MANIFEST = ROOT / "references/bluemagpie-v2-features.json"
MAGIC = b"OFfeats1"


def index(keys):
    """Keep model IDs as offsets into the key list, plus an open-addressed hash index."""
    size = 1 << (2 * len(keys) - 1).bit_length()
    slots = array("I", [0]) * size
    offsets = array("I", [0])
    require(sys.byteorder == "little" and offsets.itemsize == 4, "expected LE uint32")
    blob = bytearray()
    worst = 0
    for i, key in enumerate(keys):
        data = key.encode()
        require(data, "empty PKU key")
        h = 2166136261
        for b in data:
            h = ((h ^ b) * 16777619) & 0xFFFFFFFF
        pos = h & (size - 1)
        probes = 1
        while slots[pos]:
            pos = (pos + 1) & (size - 1)
            probes += 1
        worst = max(worst, probes)
        slots[pos] = i + 1
        blob.extend(data)
        offsets.append(len(blob))
    require(worst <= 128, "excessive PKU collisions")
    header = struct.pack("<III", len(keys), size, len(blob))
    return header + slots.tobytes() + offsets.tobytes() + blob, {
        "keys": len(keys),
        "slots": size,
        "longest_probe": worst,
        "utf8": len(blob),
    }


def ordered(table, count):
    keys = [None] * count
    for key, i in table.items():
        require(
            type(i) is int and 0 <= i < count and keys[i] is None, "invalid feature ID"
        )
        keys[i] = key
    require(None not in keys and keys[0] == "$$", "incomplete PKU features")
    return keys


def export(dest):
    from magpie_pku import Tokenizer
    from spacy_pkuseg.config import config

    require(
        (config.wordMin, config.wordMax, config.wordFeature, config.numLetterNorm)
        == (2, 6, True, True),
        "PKU configuration",
    )
    reader = Tokenizer()
    cut = reader.decoders["cut"].extractor
    pos = reader.decoders["postag"].extractor
    require(
        len(cut.unigram) == 43100 and "**noWord" not in cut.unigram,
        "unknown PKU unigram table",
    )
    # All 50 pair candidates containing an absent word are misses in this release.
    require(
        not any("**noWord" in k for k in cut.feature_to_idx),
        "PKU uses absent-word features",
    )
    meta = {
        "source": PIN["commit"],
        "revision": PIN["revision"],
        "format": MAGIC.decode(),
    }
    dest.mkdir(mode=0o700, exist_ok=False)
    path = dest / "features.bin"
    with path.open("xb") as f:
        f.write(MAGIC)
        for name, keys in (
            ("cut", ordered(cut.feature_to_idx, 937701)),
            ("postag", ordered(pos.feature_to_idx, 166261)),
            ("unigram", sorted(cut.unigram)),
        ):
            data, meta[name] = index(keys)
            f.write(data)
    meta["files"] = {path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}}
    return meta


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    prepare()
    result = export(folder)
    if MANIFEST.exists():
        require(result == json.loads(MANIFEST.read_bytes()), "PKU features changed")
    (folder / "export.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
