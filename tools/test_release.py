"""Regression tests for public-source packaging. All sample credentials are synthetic."""

import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

import check_release as release


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "tools").mkdir()
        shutil.copyfile(release.ROOT / ".gitignore", self.root / ".gitignore")
        self.files = [".gitignore", "README.md", release.LIST]
        (self.root / release.LIST).write_text("\n".join(self.files) + "\n")
        (self.root / "README.md").write_text("Public\n")

    def test_local_files_never_enter_archive(self):
        subprocess.run(["git", "init", "-q", self.root], check=True)
        for name in (".local/history/archive.md", ".env", "weights.bin", "clip.wav"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("private")
        tree = release.source_tree(self.root)
        self.assertEqual(list(tree), self.files)
        dest = self.root / "one.tar.gz"
        release.archive(tree, dest)
        with tarfile.open(dest) as tar:
            self.assertEqual(
                tar.getnames(), ["openformosa-rs/" + name for name in self.files]
            )
            for item in tar:
                self.assertEqual(
                    (item.uid, item.gid, item.mtime, item.uname, item.gname),
                    (0, 0, 0, "", ""),
                )
                self.assertTrue(item.isfile())
        with self.assertRaises(FileExistsError):
            release.archive(tree, dest)
        second = self.root / "two.tar.gz"
        release.archive(release.source_tree(self.root), second)
        self.assertEqual(dest.read_bytes(), second.read_bytes())

    def test_unlisted_file(self):
        (self.root / "scratch.md").write_text("private")
        with self.assertRaisesRegex(ValueError, "unlisted"):
            release.source_tree(self.root)

    def test_symbolic_link(self):
        path = self.root / "README.md"
        path.rename(self.root / ".env")
        path.symlink_to(".env")
        with self.assertRaisesRegex(ValueError, "regular file"):
            release.source_tree(self.root)

    def test_secret_or_binary(self):
        for value in (
            b"hf_" + b"X" * 32,
            b"-----BEGIN " + b"PRIVATE KEY-----",
            b"/Users/" + b"example/file",
            b"api_key=" + b"0" * 20,
            b"\x00",
        ):
            with self.assertRaises(ValueError):
                release.validate("README.md", value)
        with self.assertRaisesRegex(ValueError, "Flash window"):
            release.validate(release.WINDOW, b"changed")

    def test_missing_ignore_rule(self):
        (self.root / ".gitignore").write_text("")
        with self.assertRaisesRegex(ValueError, "unprotected"):
            release.candidates(self.root)

    def test_demo_assets_require_exact_path_and_bytes(self):
        for name in release.DEMO_SHA256:
            with self.subTest(name=name):
                data = (release.ROOT / name).read_bytes()
                release.validate(name, data)
                with self.assertRaisesRegex(ValueError, "changed demo"):
                    release.validate(name, data[:-1] + bytes([data[-1] ^ 1]))
                for other in release.DEMO_SHA256:
                    if other != name:
                        with self.assertRaisesRegex(ValueError, "changed demo"):
                            release.validate(other, data)
                with self.assertRaisesRegex(ValueError, "binary file"):
                    release.validate("docs/demos/copy-" + Path(name).name, data)

    def test_notice_drift(self):
        files = release.source_tree(release.ROOT)
        release.check_notices(files)
        renamed = files["Cargo.lock"].replace(
            b'name = "openformosa-mcp"', b'name = "unknown"'
        )
        with self.assertRaisesRegex(ValueError, "check workspace names"):
            release.check_notices({**files, "Cargo.lock": renamed})
        for name in (
            "NOTICE",
            "crates/runtime/src/flash/NOTICE",
            "licenses/CARGO.txt",
            "licenses/barbet-sft/LICENSE_DATA.md",
        ):
            with self.assertRaises(ValueError):
                release.check_notices({**files, name: b"changed"})
