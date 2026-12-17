"""Validate the upstream PKU tag and feature indices before conversion."""

import json
import sys
from hashlib import sha256

from magpie_engine import ROOT, require

MANIFEST = ROOT / "references/bluemagpie-v2-viterbi.json"


class Decoder:
    def __init__(self, obj, pin):
        model = obj.model
        weights = model.w
        require(
            (model.n_tag, model.n_feature) == (pin["tags"], pin["features"])
            and weights.shape == (model.n_tag * (model.n_tag + model.n_feature),)
            and weights.dtype.str == "<f8"
            and sys.byteorder == "little"
            and weights.flags.c_contiguous
            and weights.flags.aligned
            and sha256(memoryview(weights)).hexdigest() == pin["weights_sha256"]
            and sha256(json.dumps(obj.idx_to_tag, sort_keys=True).encode()).hexdigest()
            == pin["labels_sha256"],
            "unexpected PKU layout, weights or labels",
        )
        self.extractor = obj.feature_extractor
        self.labels = obj.idx_to_tag
        self.size = model.n_tag
        self.weights = weights


class Tokenizer:
    def __init__(self):
        from frontend import Frontend

        self.engine = engine = Frontend().f.tokenizer.tokenizer
        pin = json.loads(MANIFEST.read_bytes())
        self.decoders = {
            "cut": Decoder(engine, pin["cut"]),
            "postag": Decoder(engine.tagger, pin["postag"]),
        }
