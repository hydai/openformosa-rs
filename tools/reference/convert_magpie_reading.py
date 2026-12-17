"""Index the pinned V2 Mandarin corpus and preserve MFA dictionary order locally."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import PIN, ROOT
from magpie_engine import digest, prepare, require

READING = ROOT / ".local/magpie-v2-reading"
MANIFEST = ROOT / "references/bluemagpie-v2-reading.json"
FILES = ("lexicon.json", "counts.tsv")


def export(dest):
    from frontend import Frontend
    from hanziconv.charmap import traditional_charmap

    ref = Frontend()
    words = {
        word: [" ".join(p) for p in variants]
        for word, variants in ref.f.dictionary.items()
    }
    # A repeated source character uses its first mapping, as in HanziConv.
    convert = ref.f.hanzi.toSimplified
    simplified = {c: convert(c) for c in set(traditional_charmap) if convert(c) != c}
    lexicon = {"words": words, "prob": ref.prob, "simplified": simplified}
    dest.mkdir(mode=0o700, exist_ok=False)
    (dest / FILES[0]).write_text(
        json.dumps(
            lexicon,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    rows = 0
    with (dest / FILES[1]).open("xb") as out:
        for word, seen in sorted(ref.stats.items()):
            for phones, count in sorted(seen.items()):
                require(
                    word
                    and phones
                    and not any(c in word or c in phones for c in "\t\r\n")
                    and type(count) is int
                    and 0 < count < 2**32,
                    "invalid pronunciation count",
                )
                out.write(f"{word}\t{phones}\t{count}\n".encode())
                rows += 1
    return {
        "revision": PIN["revision"],
        "source": PIN["commit"],
        "dictionary_words": len(ref.prob),
        "words": len(words),
        "variants": sum(map(len, words.values())),
        "simplified": len(simplified),
        "corpus_words": len(ref.stats),
        "rows": rows,
        "files": {
            k: {"bytes": (dest / k).stat().st_size, "sha256": digest(dest / k)}
            for k in FILES
        },
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    dest = parser.parse_args().out
    prepare()
    meta = export(dest)
    if MANIFEST.exists():
        require(meta == json.loads(MANIFEST.read_bytes()), "reading tables changed")
    (dest / "export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
