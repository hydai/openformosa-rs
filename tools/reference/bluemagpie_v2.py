"""Audit both pinned V2 releases offline, before importing any checkpoint code."""

import ast
import json
import math
import struct
import subprocess
from argparse import ArgumentParser
from collections import Counter

from bluemagpie_v1 import ROOT, digest, require, verify_file

PIN = json.loads((ROOT / "references/bluemagpie-v2.json").read_bytes())
SOURCE = ROOT / ".local/BlueMagpie-TTS-v2"
BUNDLE = ROOT / ".local/magpie-v2-7b54570"
ENCODER = ROOT / ".local/barbet-sft-25f6d3f"


def header(path):
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        require(0 < size <= 16 << 20, "safetensors header size")
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    pos, counts = 0, Counter()
    for k, v in sorted(tensors.items(), key=lambda t: t[1]["data_offsets"][0]):
        n = math.prod(v["shape"])
        width = {"F32": 4, "BF16": 2, "I64": 8}[v["dtype"]]
        require(v["data_offsets"] == [pos, pos + n * width], "tensor size " + k)
        counts[v["dtype"]] += n
        pos += n * width
    require(size + 8 + pos == path.stat().st_size, "safetensors payload")
    return {"tensors": len(tensors), "elements": dict(counts)}


CHECK_WORKERS = 3


def verify_snapshots(parallel):
    files = [
        (folder / name, entry)
        for folder, field in ((BUNDLE, "files"), (ENCODER, "encoder_files"))
        for name, entry in PIN[field].items()
    ]
    if not parallel:
        for path, entry in files:
            verify_file(path, entry)
        return
    from concurrent.futures import ThreadPoolExecutor

    # Keep SHA-256 over each entire file. Start the largest files first,
    # then surface errors in the original manifest order and join all jobs.
    with ThreadPoolExecutor(max_workers=CHECK_WORKERS) as pool:
        jobs = {
            path: pool.submit(verify_file, path, entry)
            for path, entry in sorted(files, key=lambda item: -item[1]["bytes"])
        }
        for path, _ in files:
            jobs[path].result()


def verify(*, parallel=False):
    head = subprocess.check_output(
        ["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True
    ).strip()
    require(head == PIN["commit"], "V2 upstream revision")
    for k, h in PIN["source_sha256"].items():
        require(digest(SOURCE / k) == h, k)
    verify_snapshots(parallel)
    checks = (BUNDLE / "SHA256SUMS").read_text().splitlines()
    sums = {name: h for h, name in (line.split("  ", 1) for line in checks)}
    # The model card diverges from SHA256SUMS at this exact release.
    # Its file bytes and the sums file were independently verified above.
    expected = {
        k: v["sha256"]
        for k, v in PIN["files"].items()
        if k not in (".gitattributes", "SHA256SUMS")
    }
    require(
        len(sums) == len(checks) and sums.keys() == expected.keys(),
        "bundle checksum scope",
    )
    mismatches = {
        k: {"listed": sums[k], "actual": v} for k, v in expected.items() if v != sums[k]
    }
    require(
        mismatches
        == {
            "README.md": {
                "listed": "397a7ab9b8fc038c22364ab9f91cee9507930d688a2d16d210ff77d90eae5236",
                "actual": "a631d0dbf355879ed6031ba791249d20ed558e8dc2db73ab428bd03d02eac557",
            }
        },
        "V2 upstream checksum drift",
    )
    config = json.loads((BUNDLE / "config.json").read_bytes())
    require(
        config["version"] == "2.0.0"
        and config["sample_rate"] == 16000
        and config["text_encoder"] == PIN["encoder"],
        "V2 config",
    )
    manifest = json.loads((ENCODER / "release_manifest.json").read_bytes())
    require(
        manifest["repo_id"] == PIN["encoder"]
        and manifest["version"] == "v0.1.1"
        and manifest["files"].keys()
        == PIN["encoder_files"].keys() - {".gitattributes", "release_manifest.json"},
        "encoder identity",
    )
    for k, v in manifest["files"].items():
        require(all(v[f] == PIN["encoder_files"][k][f] for f in ("bytes", "sha256")), k)
    renderer = header(BUNDLE / "renderer.safetensors")
    encoder = header(ENCODER / "model.safetensors")
    baseline = json.loads((ROOT / "references/barbet-sft.json").read_bytes())
    matches = [
        k
        for k, v in baseline["files"].items()
        if v["sha256"] == PIN["encoder_files"][k]["sha256"]
    ]
    return {
        "commit": head,
        "revision": PIN["revision"],
        "encoder_revision": PIN["encoder_revision"],
        "sample_rate": config["sample_rate"],
        "source_files": len(PIN["source_sha256"]),
        "counts": {k: len(PIN[k]) for k in ("files", "encoder_files")},
        "bytes": {
            k: sum(x["bytes"] for x in PIN[k].values())
            for k in ("files", "encoder_files")
        },
        "bundle_checksums": len(sums),
        "checksum_mismatches": mismatches,
        "manifest_checksums": len(manifest["files"]),
        "watermark_sha256": sums["watermark/generator.pth"],
        "renderer": renderer,
        "encoder": encoder,
        "identical_to_phase0": matches,
    }


def tables():
    """Check upstream install_assets.py outputs, without modifying the checkout."""
    installer = SOURCE / "scripts/install_assets.py"
    require(
        digest(installer) == PIN["source_sha256"]["scripts/install_assets.py"],
        "installer",
    )
    links = {}
    for expr in ast.parse(installer.read_text()).body:
        if isinstance(expr, ast.Assign) and expr.targets[0].id in ("LINKS", "OPTIONAL"):
            links.update(ast.literal_eval(expr.value))
    require(len(links) == 19, "asset link scope")
    for local, target in links.items():
        path = SOURCE / local
        require(
            target in PIN["files"]
            and path.is_symlink()
            and path.resolve() == BUNDLE / target,
            local,
        )
    path = SOURCE / "nan/models/accent_regions.json"
    regions = json.loads(path.read_bytes())
    rows = sum(len(v) for v in regions.values())
    require(len(regions) == 304 and rows == 320, "place readings")
    return {
        "links": len(links),
        "characters": len(regions),
        "readings": rows,
        "sha256": digest(path),
    }


def marker():
    # download_assets.py creates this sidecar. The Hub release omits it.
    path = ENCODER / "resolved_commit.txt"
    if not path.exists():
        with path.open("x") as f:
            print(PIN["encoder_revision"], file=f)
    require(
        path.read_text().strip() == PIN["encoder_revision"],
        "wrong encoder revision marker",
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--prepare",
        action="store_true",
        help="create missing sidecar after verifying all files",
    )
    p.add_argument(
        "--tables",
        action="store_true",
        help="also check the local links and accent table",
    )
    args = p.parse_args()
    report = verify()
    if args.prepare:
        marker()
    if args.tables:
        report["tables"] = tables()
    print(json.dumps(report, indent=2))
