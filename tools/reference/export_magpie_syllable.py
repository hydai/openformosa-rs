"""Freeze BlueMagpie's Mandarin vote, homophone and spelling tables locally."""

import csv
import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from bluemagpie_v2 import PIN
from magpie_engine import prepare, require

VOTES = "b57c1120ef633028da7f69af36738b1060afa2703b2ff76c7d52c5c39d92c192"
HOMOPHONES = "b26dc59f39d391c4ef6ef714c26ec0344007b1acd3383db464cc02dbca6cc5e1"


def encode(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def canonical(data):
    return json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode()


def check_voting():
    import frontend

    # Isolate the upstream tie and frequency rules from the acoustic model.
    # A corpus character has one vote even with many more occurrences.
    f = frontend.Frontend.__new__(frontend.Frontend)
    f.f = SimpleNamespace(
        to_pinyin={
            "甲": "mā",
            "乙": "mā",
            "丙": "bā",
            "丁": "bā",
            "戊": "dā",
            "己": "dā",
            "庚": "lā",
        }.__getitem__,
        hanzi=SimpleNamespace(toSimplified=lambda x: x),
        dictionary={"丙": [["a"], ["b"]], "丁": [["b"]], "庚": [["e"]]},
    )
    stats = {
        "甲": {"a˥": 5},
        "乙": {"o˥": 99},
        "戊": {"i˥": 19},
        "己": {"u˥": 12, "u˩": 8},
        "庚": {"x": 4},
    }
    with patch.object(frontend, "STATS") as source:
        source.exists.return_value = True
        source.read_text.return_value = json.dumps({"words": stats})
        votes = f.syllable_table()
        require(
            votes == {"ma": ["a"], "ba": ["b"], "da": ["i"], "la": ["e"]},
            "vote threshold or tie",
        )
        require(
            f.homophone(["i˥"]) is None and f.homophone(["u˥"]) == "己",
            "homophone threshold",
        )
        stats["甲"] = {"o˥": 99}
        f._homo = None
        source.read_text.return_value = json.dumps({"words": stats})
        require(f.homophone(["o˥"]) == "甲", "homophone tie")
    print(
        "release vote order, 4/5 and 19/20 thresholds, split votes and equal counts OK"
    )


def tables():
    from dragonmapper import transcriptions as trans
    from dragonmapper.data import load_data_file
    from frontend import Frontend

    frontend = Frontend()
    votes = frontend.syllable_table()
    frontend.homophone([])
    homo = frontend._homo
    require(sha256(canonical(votes)).hexdigest() == VOTES, "release vote drift")
    require(
        sha256(canonical(homo)).hexdigest() == HOMOPHONES, "release homophone drift"
    )
    # The CSV header is not a syllable. Keep the converter's spelling even
    # where it differs from the raw Pinyin column.
    zhuyin = {}
    bases = set()
    for row in csv.DictReader(load_data_file("transcriptions.csv")):
        bases.add(row["Pinyin"])
        for mark in ("", "ˊ", "ˇ", "ˋ", "˙"):
            token = row["Zhuyin"] + mark
            numbered = trans.zhuyin_to_pinyin(token, accented=False)
            zhuyin[token] = numbered
            bases.add(numbered.rstrip("012345"))
    accents = {
        base: trans.numbered_to_accented(base.replace("ü", "v") + "1").lower()
        for base in bases - votes.keys()
    }
    return {"votes": votes, "homophones": homo, "zhuyin": zhuyin, "accents": accents}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare()
    check_voting()
    data = tables()
    raw = canonical(data)
    meta = {
        "revision": PIN["revision"],
        "entries": {k: len(v) for k, v in data.items()},
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
    }
    args.out.mkdir(mode=0o700, exist_ok=False)
    (args.out / "syllables.json").write_bytes(raw)
    (args.out / "export.json").write_bytes(encode(meta) + b"\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
