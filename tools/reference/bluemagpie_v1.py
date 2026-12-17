"""Pinned BlueMagpie V1 sources and inputs. Never import a model from the network."""

import json
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save_json(path, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as dest:
        dest.write(text + "\n")


PIN = json.loads((ROOT / "references/bluemagpie-v1.json").read_bytes())
MODEL = ROOT / ".local/magpie-b395556"
RESEARCH = "checkpoints/speaker_b_embedding.pt"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify_file(path, entry):
    require(
        path.is_file()
        and path.stat().st_size == entry["bytes"]
        and digest(path) == entry["sha256"],
        f"wrong snapshot file {path.name}",
    )


def verify(folder, speaker=False):
    for name, entry in PIN["files"].items():
        if speaker or name != RESEARCH:
            verify_file(folder / name, entry)
    release = json.loads((folder / "release_metadata.json").read_bytes())
    for name in ("pytorch_model.bin", "audiovae.pth"):
        require(
            release["artifacts"][name]["sha256"] == PIN["files"][name]["sha256"], name
        )


def research_voice(folder):
    import torch

    raw = torch.load(folder / RESEARCH, weights_only=True, map_location="cpu")
    t = raw["embedding"].float().contiguous()
    require(
        list(t.shape) == [192] and torch.isfinite(t).all().item(), "Speaker B shape"
    )
    return t
