"""Audit the public source tree without using the developer's Git index or global ignores."""

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = "tools/release-files.txt"
PROJECT = "openformosa-rs"
WINDOW = "references/flash-hann.f32le"
WINDOW_HASH = "32abd116ff0651ceb4a25dadedcb602cd05128e7d76578f772558f1bd7938523"
DEMO_SHA256 = {
    "docs/demos/bluemagpie-v1.wav": "ddfc47da4011a3984fa7beedad41e2fa30062d3c3b84c58a873d005b6d9a6874",
    "docs/demos/bluemagpie-v2.wav": "a94bcb2106b9cd7217cec76089b33a6a0883621cabf92390d11db52cfa689b57",
    "docs/demos/hualien.png": "cc08ce79d157d622fa3a7212ed0bbcf0b26ba8f22aa87a591bbc32fa73730d16",
}
PROTECTED = (
    ".local/history/archive.md",
    "target/release/app",
    "evidence/raw.json",
    "crates/example/.env",
    ".env.development",
    ".netrc",
    ".ssh/id_ed25519",
    ".cache/huggingface/token",
    ".hf_token",
    "credentials.json",
    ".mcp.json",
    "mcp.json",
    "test.key",
    "key.pem",
    "client.p12",
    "a.safetensors",
    "model.pt",
    "model.pth",
    "model.onnx",
    "feature.f32le",
    "sample.wav",
    "docs/demos/recording.wav",
    "docs/demos/scan.png",
    "private-copy/bluemagpie-v1.wav",
    "private-copy/hualien.png",
    "clips/a.s16le",
    "x.mlpackage/x",
    "out.jsonl",
    "scan.jpg",
    "review.pdf",
    "models/local.json",
    "report.ndjson",
    ".codex/history.jsonl",
    "recording.flac",
    "input.tsv",
    "test.gputrace/data",
    "weights/dict.json",
    "x.tar.gz",
)
SENSITIVE = re.compile(
    rb"\bhf_[A-Za-z0-9]{18,}|(?:github_pat_|gh[pousr]_|sk-(?:proj-)?|glpat-|xox[baprs]-|AKIA)[\w-]{16,}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY-----|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"
    rb"|(?i:https?://[^/\s<>\"']+@|[?&](?:token|access_token|api_key|x-amz-signature)=[^\s&]{8,})"
    rb"|(?i:\b(?:password|passwd|api[_-]?key|client[_-]?secret|access[_-]?token|hf[_-]?token)"
    rb"[\s'\"]*[:=][\s'\"]*[\w./+=-]{8,}|bearer\s+[\w.+=/-]{16,})"
    rb"|/(?:Users|home|private/var/folders)/[\w.-]+|[A-Za-z]:\\Users\\[^\\\s]+"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def candidates(root):
    # A new bare index also works in an unpacked tarball. Never honor a user's global ignore file.
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            "PATH": os.environ["PATH"],
            "HOME": tmp,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }
        subprocess.run(["git", "init", "--bare", "-q", tmp], check=True, env=env)
        git = ["git", "--git-dir=" + tmp, "--work-tree=" + str(root)]
        names = subprocess.check_output(
            [*git, "ls-files", "--others", "--exclude-standard", "-z"],
            cwd=root,
            env=env,
        )
        result = subprocess.run(
            [*git, "check-ignore", "--no-index", "-z", "--stdin"],
            cwd=root,
            env=env,
            input=("\0".join(PROTECTED) + "\0").encode(),
            stdout=subprocess.PIPE,
            check=False,
        )
        ignored = set(result.stdout.decode().split("\0"))
        missing = set(PROTECTED) - ignored
        require(
            result.returncode == 0 and not missing,
            f"unprotected file patterns: {sorted(missing)}",
        )
    return {os.fsdecode(p) for p in names.split(b"\0") if p}


def validate(name, data):
    if name in DEMO_SHA256:
        require(
            hashlib.sha256(data).hexdigest() == DEMO_SHA256[name], f"changed demo: {name}"
        )
        return
    if name == WINDOW:
        require(hashlib.sha256(data).hexdigest() == WINDOW_HASH, "changed Flash window")
        return
    require(
        len(data) <= 1024 * 1024 and b"\0" not in data, f"large or binary file: {name}"
    )
    data.decode("utf-8")
    require(not SENSITIVE.search(data), f"possible credential or local path: {name}")


def source_tree(root):
    paths = (root / LIST).read_text().splitlines()
    require(paths == sorted(set(paths)) and LIST in paths, "invalid release list")
    actual = candidates(root)
    require(
        actual == set(paths),
        f"review unlisted or missing paths: {sorted(actual ^ set(paths))}",
    )
    files = {}
    for name in paths:
        path = root / name
        require(
            path.is_file() and not path.is_symlink() and path.resolve() == path,
            f"expected a regular file: {name}",
        )
        data = path.read_bytes()
        validate(name, data)
        files[name] = data
    return files


def check_notices(files):
    for catalogue in ("licenses/openformosa.json", "licenses/models.json"):
        entries = json.loads(files[catalogue])
        require(
            len(entries) == (7 if catalogue.endswith("models.json") else 6),
            "check upstream scope",
        )
        for key, item in entries.items():
            if "repo" in item:
                ref = "bluemagpie-v2" if key == "barbet-v2" else key
                pin = json.loads(files["references/" + ref + ".json"])
                prefix = "encoder_" if key == "barbet-v2" else ""
                repo = pin["encoder"] if prefix else pin["repo"]
                require(
                    repo == item["repo"]
                    and pin[prefix + "revision"] == item["revision"],
                    key,
                )
            for source, record in item["files"].items():
                original = files[record["path"]][: record["bytes"]]
                require(
                    hashlib.sha256(original).hexdigest() == record["sha256"],
                    f"{key}/{source}",
                )
                if "repo" not in item and source.startswith("NOTICE"):
                    require(
                        original.strip() in files["NOTICE"],
                        f"missing root NOTICE for {key}",
                    )
    packages = tomllib.loads(files["Cargo.lock"].decode())["package"]
    notices = files["licenses/CARGO.txt"].decode().splitlines()
    expected = [
        f"https://crates.io/crates/{p['name']}/{p['version']}"
        for p in packages
        if "source" in p
    ]
    require(
        [
            line.split()[0]
            for line in notices
            if line.startswith("https://crates.io/crates/")
        ]
        == expected,
        "regenerate licenses/CARGO.txt after changing Cargo.lock",
    )
    local = {p["name"] for p in packages if "source" not in p}
    expected_local = {
        PROJECT,
        PROJECT + "-runtime",
        PROJECT + "-pku",
        PROJECT + "-g2p",
        "openformosa-mcp",
    }
    require(local == expected_local, "check workspace names")


def archive(files, dest):
    # Only archive bytes that passed the scan. Omit host names, owner IDs, times and extended attrs.
    with (
        dest.open("xb") as out,
        gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(PROJECT + "/" + name)
            info.size = len(data)
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(data))
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, help="write a new .tar.gz after validation"
    )
    args = parser.parse_args()
    tree = source_tree(ROOT)
    check_notices(tree)
    print(
        f"{len(tree)} public files, {len(PROTECTED)} exclusions and upstream notices checked"
    )
    if args.archive:
        archive(tree, args.archive)
