"""Rebuild third-party credits from checksum-verified archives after cargo fetch --locked."""

import argparse
import hashlib
import io
import json
import os
import re
import tarfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "licenses/CARGO.txt"
NAMES = re.compile(
    r"(?:LICEN[CS]E|NOTICE|COPYING|COPYRIGHT|UNLICENSE)(?:$|[-.].*)", re.IGNORECASE
)
OBJC = {
    "objc2",
    "objc2-encode",
    "objc2-foundation",
    "objc2-core-foundation",
    "objc2-metal",
    "dispatch2",
}


def package(entry, cache):
    name = entry["name"]
    key = f"{name}-{entry['version']}"
    if entry["source"] != "registry+https://github.com/rust-lang/crates.io-index":
        raise ValueError(f"review non-registry source for {key}")
    for path in sorted(cache.glob(f"*/{key}.crate")):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == entry["checksum"]:
            break
    else:
        raise ValueError(f"missing or invalid {key}.crate, run cargo fetch --locked")

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        meta = tomllib.loads(tar.extractfile(key + "/Cargo.toml").read().decode())[
            "package"
        ]
        if (name, entry["version"]) != (meta["name"], meta["version"]):
            raise ValueError(f"manifest mismatch for {key}")
        docs = {}
        for item in tar:
            p = Path(item.name).relative_to(key)
            if item.isfile() and p.suffix != ".rs" and NAMES.fullmatch(p.name):
                docs[str(p)] = tar.extractfile(item).read().decode()
        note = ""
        if not docs:
            if name in OBJC and "MIT" in meta["license"].split():
                rev = json.load(tar.extractfile(key + "/.cargo_vcs_info.json"))["git"][
                    "sha1"
                ]
                note = f"MIT, licenses/objc2/ — https://github.com/madsmtm/objc2/blob/{rev}/LICENSE.md"
                for filename in ("LICENSE.md", "MIT.txt"):
                    docs["supplement/" + filename] = (
                        ROOT / "licenses/objc2" / filename
                    ).read_text()
            elif name == "r-efi" and "Apache-2.0" in meta["license"].split():
                note = "Apache-2.0 — https://github.com/r-efi/r-efi"
                docs["supplement/LICENSE"] = (ROOT / "LICENSE").read_text()
            else:
                raise ValueError(f"review missing license for {key}")
    return meta["license"], docs, note


def generate(cache):
    entries = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    lines = [
        "openformosa-rs · Cargo.lock",
        "包含所有平台、建置與選用依賴。各套件沿用原授權，編號相同代表共用同一份原文。",
        "supplement 表示套件壓縮檔未附條款，另依該版本授權選項補列。",
        "",
    ]
    texts = {}
    for entry in entries:
        if "source" not in entry:
            continue
        license_id, docs, note = package(entry, cache)
        lines.append(
            "https://crates.io/crates/{name}/{version}  ".format(**entry) + license_id
        )
        if note:
            lines.append("  " + note)
        for filename, content in sorted(docs.items()):
            if not content.strip():
                raise ValueError(f"empty license in {entry['name']}")
            number = texts.setdefault(content, len(texts) + 1)
            lines.append(f"  [{number:03}] {filename}")
    for content, number in texts.items():
        lines.extend(("", f"=== [{number:03}] ===", content))
    return ("\n".join(lines) + "\n").encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = generate(
        Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry/cache"
    )
    if parser.parse_args().check:
        if result != OUTPUT.read_bytes():
            raise SystemExit("Cargo notices are stale")
    else:
        OUTPUT.write_bytes(result)
    print(result.count(b"https://crates.io/crates/"), "Cargo packages checked")
