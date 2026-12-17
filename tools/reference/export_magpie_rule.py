"""Pack the pinned, presorted D48 Mandarin rule. Keep all derived bytes local."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from struct import Struct

from bluemagpie_v2 import BUNDLE
from magpie_engine import digest, prepare, require

SYMBOLS = BUNDLE / "third_party/mfa_mandarin/g2p/mandarin_taiwan_mfa/graphemes.sym"
PHONES = SYMBOLS.with_name("phones.sym")
MODEL = SYMBOLS.with_name("model.fst")
STATE = Struct("<IQ")
ARC = Struct("<IIII")

HEADER = Struct("<8sIII")
NODE = Struct("<II")
EDGE = Struct("<HHII")
MAGIC = b"OFMRULE1"
STATES, ARCS = 952090, 1698598
SIZE = HEADER.size + STATES * NODE.size + ARCS * EDGE.size
SORTED = "445173ac477b1ad587d978ca4fdffa76bad975124522d5e160bfa3b836ffae32"
SOURCE = "fbf0ee15c724e11ddd6a736e1c955502c950aa2da2251b8d278e59af1e8dbaba"


def encode(raw, states, arcs):
    base = HEADER.size + NODE.size * states
    out = bytearray(base + EDGE.size * arcs)
    HEADER.pack_into(out, 0, MAGIC, states, arcs, 0)
    pos, index = 0, 0
    for i in range(states):
        final, degree = STATE.unpack_from(raw, pos)
        pos += STATE.size
        require(degree <= arcs - index, "invalid degree")
        NODE.pack_into(out, HEADER.size + i * NODE.size, index, final)
        end = pos + degree * ARC.size
        for arc in ARC.iter_unpack(raw[pos:end]):
            EDGE.pack_into(out, base + index * EDGE.size, *arc)
            index += 1
        pos = end
    require(index == arcs and pos == len(raw), "trailing or truncated graph")
    return out


def sorted_copy(rule, flag):
    require(rule.num_states() == 952090, "wrong Mandarin G2P transducer")
    result = rule.copy().arcsort("ilabel")
    require(
        result is not rule
        and result.num_states() == rule.num_states()
        and result.properties(flag, True) & flag,
        "failed to sort G2P arcs",
    )
    return result


def symbols(table):
    return [
        (int(index), symbol)
        for symbol, index in (
            line.split("\t") for line in table.read_text().splitlines()
        )
    ]


def stripped(rule):
    require(list(rule.input_symbols()) == symbols(SYMBOLS), "input table drift")
    require(list(rule.output_symbols()) == symbols(PHONES), "output table drift")
    return (
        rule.copy().set_input_symbols(None).set_output_symbols(None).write_to_string()
    )


def canonical():
    import pynini

    require(digest(MODEL) == SOURCE, "unexpected G2P model")
    rule = sorted_copy(pynini.Fst.read(str(MODEL)), pynini.I_LABEL_SORTED)
    require(rule.start() == 0 and rule.num_states() == STATES, "wrong rule shape")
    raw = stripped(rule)
    require(sha256(raw[66:]).hexdigest() == SORTED, "D53 order or weight drift")
    return raw


def export(directory):
    prepare()
    raw = canonical()
    data = encode(memoryview(raw)[66:], STATES, ARCS)
    info = {
        "format": MAGIC.decode(),
        "states": STATES,
        "arcs": ARCS,
        "start": 0,
        "source": SOURCE,
        "graphemes": digest(SYMBOLS),
        "phones": digest(PHONES),
        "sorted_sha256": SORTED,
        "bytes": len(data),
        "sha256": sha256(data).hexdigest(),
    }
    directory.mkdir(mode=0o700)
    with (directory / "rule.bin").open("xb") as f:
        f.write(data)
    with (directory / "rule.json").open("x") as f:
        print(json.dumps(info, indent=2), file=f)
    print(json.dumps(info))
    print("presorted rule export", info["bytes"], info["sha256"], "OK")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    export(p.parse_args().directory)
