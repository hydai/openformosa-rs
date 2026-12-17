"""Offline CPU reference host for the pinned BlueMagpie V2 engine."""

import os
import sys

from bluemagpie_v2 import (
    BUNDLE,
    ENCODER,
    ROOT,
    SOURCE,
    digest,
    marker,
    require,
    tables,
    verify,
)

PKU = ROOT / ".local/magpie-tools/pkuseg"
ARCHIVES = {
    "spacy_ontonotes": "b216e7f92de7ae285aeab8feba2faa8ea8216e5995ff6fb3d391cc8356db1bfe",
    "postag": "afdf15f4e39bc47a39be4c37e3761b0c8f6ad1783f3cd3aff52984aebc0a1da9",
}


PKU_FILES = {
    "postag/features.pkl": "17d734c186a0f6e76d15f4990e766a00eed5f72bea099575df23677435ee749d",
    "postag/weights.npz": "2bbd53b366be82a1becedb4d29f76296b36ad7560b6a8c85d54054900336d59a",
    "spacy_ontonotes/features.msgpack": "fd4322482a7018b9bce9216173ae9d2848efe6d310b468bbb4383fb55c874a18",
    "spacy_ontonotes/weights.npz": "5ada075eb25a854f71d6e6fa4e7d55e7be0ae049255b1f8f19d05c13b1b68c9e",
}


def _verify_assets():
    verify()
    marker()
    tables()
    for name, h in ARCHIVES.items():
        require(
            digest(PKU / (name + ".zip")) == h and (PKU / name).is_dir(),
            "PKU model " + name,
        )
    for name, h in PKU_FILES.items():
        require(digest(PKU / name) == h, "PKU file " + name)


def _offline():
    os.environ.pop("ZH2TW_URL", None)
    os.environ.update(
        AF_BUNDLE=str(BUNDLE),
        AF_TEXT_LM=str(ENCODER),
        PKUSEG_HOME=str(PKU),
        HF_HOME=str(ROOT / ".local/magpie-tools/hf"),
        HF_HUB_OFFLINE="1",
        AF_FRONTEND_PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="4",
        VECLIB_MAXIMUM_THREADS="4",
    )


def prepare():
    """Verify release assets before importing any upstream Python modules."""
    _verify_assets()
    _offline()
    sys.path.insert(0, str(SOURCE / "renderer-v5"))
    import torch

    torch.set_num_threads(4)


def load_engine():
    prepare()
    import engine
    import torch

    torch.manual_seed(0)
    return engine.Engine(device="cpu", flow_dtype=torch.float32, prior=None, g2p=False)
