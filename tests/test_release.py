"""Release-level checks that run without torch or any model weights."""

import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADS = ROOT / "robustleaflab" / "directional_weights"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ReleaseManifestTest(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((ROOT / "release-manifest.json").read_text(encoding="utf-8"))
        self.releases = {release["version"]: release for release in self.manifest["releases"]}

    def test_declares_each_release_separately(self):
        self.assertEqual(self.manifest["format"], 2)
        self.assertIn("v0.1.0", self.releases)
        self.assertEqual(self.manifest["latest"], "v0.2.0")

    def test_v010_keeps_six_zip_assets(self):
        assets = self.releases["v0.1.0"]["assets"]
        self.assertEqual(len(assets), 6)
        for asset in assets:
            self.assertEqual(len(asset["sha256"]), 64)
            self.assertGreater(asset["bytes"], 0)

    def test_v020_bundled_heads_match_disk(self):
        bundled = self.releases["v0.2.0"]["bundled"]
        self.assertEqual(len(bundled["files"]), 6)
        for entry in bundled["files"]:
            path = ROOT / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            self.assertEqual(sha256(path), entry["sha256"], entry["file"])
            self.assertEqual(path.stat().st_size, entry["bytes"], entry["file"])

    def test_v020_bundled_manifest_hash(self):
        bundled = self.releases["v0.2.0"]["bundled"]
        self.assertEqual(sha256(HEADS / "manifest.json"), bundled["manifest_sha256"])

    def test_v020_requires_the_core_archive(self):
        release = self.releases["v0.2.0"]
        core = next(a for a in self.releases["v0.1.0"]["assets"] if a["asset"] == "robustleaflab-core.zip")
        self.assertEqual(release["requires"]["asset"], core["asset"])
        self.assertEqual(release["requires"]["sha256"], core["sha256"])
        self.assertEqual(release["requires"]["bytes"], core["bytes"])

    def test_manifest_agrees_with_head_registry(self):
        registry = json.loads((HEADS / "manifest.json").read_text(encoding="utf-8"))
        listed = {}
        for card in registry["heads"]:
            for key in ("early_rescue", "subtype"):
                listed[card[key]["file"]] = card[key]["sha256"]
        bundled = {e["file"]: e["sha256"] for e in self.releases["v0.2.0"]["bundled"]["files"]}
        self.assertEqual(listed, bundled)

    def test_versions_agree(self):
        registry = json.loads((HEADS / "manifest.json").read_text(encoding="utf-8"))
        package = {}
        exec((ROOT / "robustleaflab" / "__init__.py").read_text(encoding="utf-8"), package)
        self.assertEqual(package["__version__"], self.manifest["latest"].lstrip("v"))
        self.assertEqual(self.manifest["latest"], registry["version"])

    def test_builder_regenerates_the_same_file(self):
        done = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "build_release_manifest.py"), "--check"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


class LicenceTest(unittest.TestCase):
    def test_mit_licence_present(self):
        body = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", body)
        self.assertIn("Permission is hereby granted", body)

    def test_notices_cover_dinov2(self):
        body = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        self.assertIn("DINOv2", body)
        self.assertIn("CC BY-NC 4.0", body)
        self.assertIn("04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48", body)

    def test_readme_documents_output_and_licence(self):
        body = (ROOT / "README.md").read_text(encoding="utf-8")
        for needle in ("## 输出字段", "LICENSE", "THIRD_PARTY_NOTICES.md", "不是概率"):
            self.assertIn(needle, body)


class HeadWeightTest(unittest.TestCase):
    def test_head_files_and_sizes(self):
        registry = json.loads((HEADS / "manifest.json").read_text(encoding="utf-8"))
        for card in registry["heads"]:
            for key in ("early_rescue", "subtype"):
                entry = card[key]
                path = HEADS / entry["file"]
                self.assertEqual(sha256(path), entry["sha256"])
                self.assertEqual(path.stat().st_size, entry["bytes"])


if __name__ == "__main__":
    unittest.main()
