"""Offline planning checks. Optionally verify the pinned local Barbet SFT files."""

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(file, prefix, width):
    result = {}
    for line in (DOCS / file).read_text(encoding="utf-8").splitlines():
        if not line.startswith("| " + prefix):
            continue
        key, *fields = map(str.strip, line.strip("|").split("|"))
        require(re.fullmatch(prefix + r"\d{2}", key) and len(fields) == width - 1,
                f"{file}: malformed row {line}")
        require(key not in result, f"{file}: duplicate {key}")
        result[key] = fields
    require(result, f"{file}: no {prefix} rows")
    return result


def headings(file, prefix):
    body = (DOCS / file).read_text(encoding="utf-8")
    ids = re.findall(r"^## (" + prefix + r"\d{2}) ", body, re.MULTILINE)
    require(ids and len(ids) == len(set(ids)), f"{file}: missing or duplicate headings")
    return set(ids)


def check_docs():
    pages = [*ROOT.glob("*.md"), *DOCS.rglob("*.md")]
    for page in pages:
        for link in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            require((page.parent / link.split("#")[0]).is_file(), f"{page.name}: missing {link}")

    goals = rows("requirements.md", "R", 5)
    tasks = rows("implementation.md", "I", 6)
    specs = headings("spec.md", "S")
    tests = headings("validation.md", "V")
    for column, expected in [(1, specs), (2, set(tasks)), (3, tests)]:
        used = {key for fields in goals.values() for key in fields[column].split()}
        require(used == expected, f"trace matrix mismatch: {sorted(used ^ expected)}")
    for goal, (_, spec, work, test) in goals.items():
        require(spec and work and test, f"{goal}: incomplete trace")

    # Requiring dependencies to precede their users also catches cycles.
    seen = set()
    done = set()
    for key, (_, status, depends, _, evidence) in tasks.items():
        deps = set() if depends == "—" else set(depends.split())
        require(deps <= seen, f"{key}: missing or out-of-order dependencies {deps - seen}")
        if status == "完成":
            require(deps <= done and "](records/" in evidence, f"{key}: check prerequisites and record")
            done.add(key)
        seen.add(key)
    print(f"{len(pages)} documents, {len(goals)} requirements, {len(specs)} specs, "
          f"{len(tasks)} work items, {len(tests)} validation cases. Local links and trace OK.")


def check_reference(ref):
    require(re.fullmatch(r"[0-9a-f]{40}", ref["revision"]), "invalid revision")
    for name, info in ref["files"].items():
        require(Path(name).name == name and info["bytes"] > 0 and
                re.fullmatch(r"[0-9a-f]{64}", info["sha256"]), f"invalid metadata: {name}")
    p = ref["profile"]
    attn, mamba = p["global_attention_layers"], p["mamba_layers"]
    require(p["num_hidden_layers"] == 29 and mamba == list(range(3, 28, 4)) and
            sorted(attn + mamba) == list(range(29)), "unexpected SFT layer schedule")
    per_token = len(attn) * 2 * p["num_key_value_heads"] * p["head_dim"] * 2
    require(per_token == 22528 and p["max_position_embeddings"] == 1048576, "recheck S04 KV estimates")
    print(f"Reference metadata only: {len(ref['files'])} files, {len(attn)} global + "
          f"{len(mamba)} Mamba2, BF16 KV {per_token} bytes/token (batch 1).")


def check_snapshot(folder, ref):
    # Barbet MLX opens every *.safetensors file; stale shards change the run.
    extra = {p.name for p in folder.glob("*.safetensors")} - ref["files"].keys()
    require(not extra, f"unexpected weights: {sorted(extra)}")
    for name, info in ref["files"].items():
        path = folder / name
        require(path.is_file(), f"missing file: {path}")
        require(path.stat().st_size == info["bytes"], f"size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        require(digest.hexdigest() == info["sha256"], f"SHA-256 mismatch: {name}")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for key, expected in ref["profile"].items():
        require(key in config and config[key] == expected, f"config mismatch: {key}")
    print(f"Verified the {len(ref['files'])} listed files and config in {folder}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="local SFT directory to check, including weights")
    args = parser.parse_args()
    try:
        check_docs()
        reference = json.loads((ROOT / "references/barbet-sft.json").read_text(encoding="utf-8"))
        check_reference(reference)
        if args.snapshot:
            check_snapshot(args.snapshot, reference)
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"check failed: {error}") from error
