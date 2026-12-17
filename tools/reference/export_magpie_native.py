"""Export the pinned language tables for Rust. No Python packages are needed at inference."""

import ast
import json
import sys
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from bluemagpie_v2 import BUNDLE, PIN, ROOT, SOURCE, require

MANIFEST = ROOT / "references/bluemagpie-v2-native.json"


def pinned(path, entry):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == entry, f"unexpected {path.name} digest")
    return data


def assignment(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return node.value
    raise ValueError(name)


def build():
    import dragonmapper.data
    from zhon import hanzi, pinyin, zhuyin

    scripts = {
        path: pinned(SOURCE / path, PIN["source_sha256"][path])
        for path in (
            "nan/tl_front.py",
            "nan/tl_phones.py",
            "nan/tailo_text.py",
            "renderer-v5/engine.py",
        )
    }
    sys.path.insert(0, str(SOURCE / "nan"))
    from tl_phones import ROW, ROW_S, symbols_of

    def table(name):
        key = "tables/" + name + ".json"
        return json.loads(pinned(BUNDLE / key, PIN["files"][key]["sha256"]))

    front = scripts["nan/tl_front.py"]
    zh = ast.literal_eval(assignment(front, "ZH"))
    fixes = ast.literal_eval(assignment(front, "TWFIX"))
    tw_only = ast.literal_eval(
        assignment(scripts["renderer-v5/engine.py"], "TW_ONLY").args[0]
    )
    rows = ROW | ROW_S
    bases = set(table("tailo_syllables"))
    for mapping in (table("han2tl"), zh, fixes):
        for text in mapping.values():
            bases.update(word.rstrip("0123456789") for word in text.split())
    # Export each supported base with every citation tone and both linking states.
    phones = {}
    for base in sorted(bases):
        for tone in "1234578":
            key = base + tone
            if symbols_of(key):
                phones[key] = [
                    [rows[s] for s in symbols_of(key, linked)]
                    for linked in (False, True)
                ]
    require(len(rows) == 220 and len(phones) > 5000, "unexpected Taiwanese inventory")
    data = {
        "zh": zh,
        "fixes": fixes,
        "tw_only": tw_only,
        "phones": phones,
        "pinyin": pinyin.syllable,
        "zhuyin": zhuyin.syllable,
        "punctuation": hanzi.punctuation,
        "vowels": pinyin.vowels,
        "lowercase": pinyin.lowercase,
    }
    files = {
        "frontend.json": json.dumps(
            data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    }
    for name in ("hanzi_pinyin_words.tsv", "hanzi_pinyin_characters.tsv"):
        files[name] = Path(dragonmapper.data.__file__).with_name(name).read_bytes()
    meta = {
        "revision": PIN["revision"],
        "packages": {k: version(k) for k in ("dragonmapper", "zhon")},
        "files": {
            k: {"bytes": len(v), "sha256": sha256(v).hexdigest()}
            for k, v in files.items()
        },
        "taiwanese_syllables": len(phones),
    }
    return meta, files


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    meta, files = build()
    require(meta == json.loads(MANIFEST.read_bytes()), "V2 frontend export drift")
    args.out.mkdir(mode=0o700)
    for name, data in files.items():
        with (args.out / name).open("xb") as f:
            f.write(data)
    print(json.dumps(meta, sort_keys=True))


if __name__ == "__main__":
    main()
