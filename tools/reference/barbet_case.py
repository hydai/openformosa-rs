"""Shared input contract for the pinned Barbet reference and live benchmarks."""

import hashlib
import importlib.metadata
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / ".local/Barbet"
MODEL = ROOT / ".local/barbet-sft-75c13b1"
FIXTURE = ROOT / "tests/fixtures/barbet-1024-128.json"
REVISION = "576e9aefb0f0571d93c839bda01c94ac8abd20a2"
PROMPT_LEN = 1024
STEPS = 128
PROBES = (1, 2, STEPS)
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "tools"))
from check_plan import check_reference, check_snapshot, require


def digest(data):
    return hashlib.sha256(data).hexdigest()


def token_hash(ids):
    return digest(struct.pack(f"<{len(ids)}I", *ids))


def save_json(path, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as dest:
        dest.write(text + "\n")


def prepare():
    """Fail before importing the upstream source if the reference has changed."""

    def git(*args):
        return subprocess.check_output(["git", "-C", SOURCE, *args], text=True).strip()

    require(git("rev-parse", "HEAD") == REVISION, "wrong upstream commit")
    require(
        not git("status", "--porcelain", "--untracked-files=no"),
        "modified upstream source",
    )
    lock = (SOURCE / "uv.lock").read_bytes()
    require(
        lock == (ROOT / "references/Barbet.uv.lock").read_bytes(), "uv.lock mismatch"
    )
    ref = json.loads((ROOT / "references/barbet-sft.json").read_text())
    check_reference(ref)
    check_snapshot(MODEL, ref)

    sys.path[:0] = [str(SOURCE / "src"), str(SOURCE / "scripts")]
    from bench_mlx import build_prompt
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        str(MODEL), local_files_only=True, trust_remote_code=False
    )
    ids = build_prompt(tok, PROMPT_LEN)
    case = {
        "upstream": REVISION,
        "model": ref["repo"],
        "revision": ref["revision"],
        "weights_sha256": ref["files"]["model.safetensors"]["sha256"],
        "tokenizer_sha256": ref["files"]["tokenizer.json"]["sha256"],
        "lock_sha256": digest(lock),
        "input_u32le_sha256": token_hash(ids),
        "batch": 1,
        "prompt_tokens": PROMPT_LEN,
        "new_tokens": STEPS,
        "decoding": "greedy, no EOS stop, no added special tokens",
        "seed": 0,
    }
    return tok, ids, case


def versions():
    return {
        "python": sys.version.split()[0],
        **{
            pkg: importlib.metadata.version(pkg)
            for pkg in (
                "torch",
                "transformers",
                "mlx",
                "mlx-metal",
                "tokenizers",
                "safetensors",
                "numpy",
            )
        },
    }
