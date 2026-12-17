"""Export only the tables needed to bind the pinned V2 phone and timing rows."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import PIN, ROOT
from magpie_engine import digest, load_engine, require

BINDING = ROOT / ".local/magpie-v2-binding"
MANIFEST = ROOT / "references/bluemagpie-v2-binding.json"


def tables(eng):
    require(
        len(eng.vocab) == 614
        and len(eng.tvocab) == 316
        and len(eng.tl_base) == 98
        and set(eng.tvocab) <= eng.vocab.keys()
        and len(eng.vowels) == 130
        and set(eng.vocab.values()) == set(range(614))
        and set(eng.tvocab.values()) == set(range(316)),
        "unexpected V2 phone tables",
    )
    return {
        "score": eng.vocab,
        "timing": eng.tvocab,
        "base": eng.tl_base,
        "elasticity": eng.elasticity,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    eng = load_engine()
    try:
        data = json.dumps(
            tables(eng),
            allow_nan=False,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    finally:
        eng.close()
    args.out.mkdir(mode=0o700, exist_ok=False)
    path = args.out / "tables.json"
    path.write_bytes(data.encode())
    meta = {
        "revision": PIN["revision"],
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }
    if MANIFEST.exists():
        require(json.loads(MANIFEST.read_bytes()) == meta, "binding tables changed")
    (args.out / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
