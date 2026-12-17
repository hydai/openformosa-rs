"""Freeze the release's voted readings and homophones for explicit overrides."""

import csv
import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import PIN, ROOT
from magpie_engine import digest, prepare, require

SWITCH = ROOT / ".local/magpie-v2-switch"
MANIFEST = ROOT / "references/bluemagpie-v2-switch.json"


def tables():
    from dragonmapper.data import load_data_file
    from frontend import Frontend

    frontend = Frontend()
    syllables = {base + tone for base in frontend.syllable_table() for tone in "12345"}
    # dragonmapper's internal lookup includes the column headings.
    rows = csv.DictReader(load_data_file("transcriptions.csv"))
    syllables.update(
        row["Zhuyin"] + tone for row in rows for tone in ("", "ˊ", "ˇ", "ˋ", "˙")
    )
    result = {}
    for syllable in sorted(syllables):
        try:
            phones = frontend.pinyin_phones([syllable])
        except ValueError:
            # Unavailable tones and out-of-vocabulary syllables use the live G2P.
            continue
        result[syllable] = [phones, frontend.homophone(phones)]
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare()
    readings = tables()
    require(
        len(readings) == 4070 and "Zhuyin" not in readings, "incomplete V2 readings"
    )
    data = json.dumps(
        readings, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    args.out.mkdir(mode=0o700, exist_ok=False)
    path = args.out / "tables.json"
    path.write_bytes(data.encode())
    meta = {
        "revision": PIN["revision"],
        "entries": len(readings),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
    }
    if MANIFEST.exists():
        require(json.loads(MANIFEST.read_bytes()) == meta, "V2 readings changed")
    (args.out / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
