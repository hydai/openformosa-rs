"""Export only the pinned PKU dictionary and FP64 arrays for the native worker."""

import json
from argparse import ArgumentParser
from pathlib import Path

from bluemagpie_v2 import PIN, ROOT
from convert_magpie_features import index
from magpie_engine import digest, prepare, require
from magpie_pku import Tokenizer

TOKENIZER = ROOT / ".local/magpie-v2-tokenizer"
MANIFEST = ROOT / "references/bluemagpie-v2-tokenizer.json"
DEFAULT = "3cf450d95719d51883fa49291302b9032372064d86805b130bb2ea0223196c67"


def export(dest):
    import spacy_pkuseg

    path = Path(spacy_pkuseg.__file__).parent / "dicts/default.pkl"
    require(digest(path) == DEFAULT, "unrecognized PKU dictionary")
    reader = Tokenizer()
    engine = reader.engine
    post = engine.postprocesser
    require(
        not engine.preprocesser.trie.children
        and post.do_process
        and not post.common_words
        and len(post.other_words) == 389925,
        "unexpected PKU dictionaries",
    )
    data, stats = index(sorted(post.other_words))
    meta = {
        "source": PIN["commit"],
        "revision": PIN["revision"],
        "default_sha256": DEFAULT,
        "dictionary": stats,
        "files": {},
    }
    dest.mkdir(mode=0o700, exist_ok=False)

    def write(name, blob):
        output = dest / name
        with output.open("xb") as out:
            out.write(blob)
        meta["files"][name] = {"bytes": output.stat().st_size, "sha256": digest(output)}

    write("dictionary.bin", b"OFwords1" + data)
    for name, decoder in reader.decoders.items():
        # Tokenizer already verified model, dtype, order, weights and label hashes.
        meta[name] = [decoder.labels[i] for i in range(decoder.size)]
        write(name + ".f64", memoryview(decoder.weights))
    return meta


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    prepare()
    result = export(folder)
    if MANIFEST.exists():
        require(result == json.loads(MANIFEST.read_bytes()), "PKU tokenizer changed")
    (folder / "export.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
