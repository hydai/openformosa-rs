"""Exercise the planning checks with temporary documents and tiny fake weights."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check_plan


class PlanTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = {"config.json": b'{"test": true}', "model.safetensors": b"mock"}
        for name, data in self.files.items():
            (self.root / name).write_bytes(data)
        self.ref = {
            "files": {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                      for name, data in self.files.items()},
            "profile": {"test": True},
        }

    def test_match(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check_plan.check_snapshot(self.root, self.ref)

    def test_mismatch(self):
        for content, reason in [(None, "missing file"), (b"bad", "size mismatch"),
                                (b"fake", "SHA-256 mismatch")]:
            with self.subTest(reason=reason):
                path = self.root / "model.safetensors"
                if content is None:
                    path.unlink()
                else:
                    path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, reason + ".*model.safetensors"):
                    check_plan.check_snapshot(self.root, self.ref)

    def test_wrong_config(self):
        self.ref["profile"]["test"] = False
        with self.assertRaisesRegex(ValueError, "config mismatch: test"):
            check_plan.check_snapshot(self.root, self.ref)

    def test_extra_shard(self):
        (self.root / "stale.safetensors").write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "unexpected weights.*stale"):
            check_plan.check_snapshot(self.root, self.ref)

    def test_wrong_layer_schedule(self):
        ref = json.loads((check_plan.ROOT / "references/barbet-sft.json").read_text())
        ref["profile"]["mamba_layers"][0] = 2
        with self.assertRaisesRegex(ValueError, "layer schedule"):
            check_plan.check_reference(ref)

    def test_invalid_documents(self):
        files = {
            "README.md": "# Overview",
            "requirements.md": "| R01 | goal | S01 | I01 | V01 |",
            "implementation.md": "| I01 | 0 | 待做 | — | task | V01 |",
            "spec.md": "## S01 spec",
            "validation.md": "## V01 test",
        }
        for name, text in files.items():
            (self.root / name).write_text(text)
        with patch.multiple(check_plan, ROOT=self.root, DOCS=self.root):
            for name, old, new, error in [
                ("README.md", "Overview", "[bad](missing.md)", "missing missing.md"),
                ("requirements.md", "S01", "S99", "trace matrix mismatch"),
                ("implementation.md", "—", "I01", "out-of-order dependencies"),
                ("implementation.md", "待做", "完成", "prerequisites and record"),
            ]:
                with self.subTest(error=error):
                    path = self.root / name
                    path.write_text(files[name].replace(old, new))
                    with self.assertRaisesRegex(ValueError, error):
                        check_plan.check_docs()
                    path.write_text(files[name])


if __name__ == "__main__":
    unittest.main()
