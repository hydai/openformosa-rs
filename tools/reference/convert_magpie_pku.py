"""Export the release's simplified-to-traditional map locally, including first-match ties."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import PIN, ROOT
from magpie_engine import digest, prepare, require

PKU_RULES = ROOT / ".local/magpie-v2-pku"
MANIFEST = ROOT / "references/bluemagpie-v2-pku.json"


def export(dest):
    from hanziconv import HanziConv
    from hanziconv.charmap import simplified_charmap

    convert = HanziConv.toTraditional
    table = {c: convert(c) for c in set(simplified_charmap) if convert(c) != c}
    require(
        all(len(v) == 1 for v in table.values()), "unexpected traditional expansion"
    )
    dest.mkdir(mode=0o700, exist_ok=False)
    path = dest / "traditional.json"
    path.write_text(
        json.dumps(table, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf8",
    )
    return {
        "revision": PIN["revision"],
        "source": PIN["commit"],
        "traditional": len(table),
        "files": {path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    dest = parser.parse_args().out
    prepare()
    meta = export(dest)
    if MANIFEST.exists():
        require(meta == json.loads(MANIFEST.read_bytes()), "traditional table changed")
    (dest / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
