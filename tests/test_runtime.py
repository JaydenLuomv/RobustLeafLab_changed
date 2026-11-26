"""End-to-end tests that need torch; they skip cleanly when it is not installed."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

HAS_TORCH = importlib.util.find_spec("torch") is not None
WEIGHTS = ROOT / "models" / "manifest.json"


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class CliSurfaceTest(unittest.TestCase):
    def run_cli(self, *argv):
        return subprocess.run(
            [sys.executable, "-m", "robustleaflab", *argv],
            cwd=ROOT, capture_output=True, text=True,
        )

    def test_list_models(self):
        from robustleaflab.models import MODEL_NAMES

        done = self.run_cli("list-models")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.split(), list(MODEL_NAMES))

    def test_version(self):
        done = self.run_cli("--version")
        self.assertEqual(done.returncode, 0, done.stderr)
        from robustleaflab import __version__

        self.assertIn(__version__, done.stdout)

    def test_missing_weights_raise_a_clear_error(self):
        done = self.run_cli("predict", "does-not-exist.jpg", "--models-dir", str(ROOT / "no-such-dir"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("Extract the core release ZIP", done.stderr)


@unittest.skipUnless(HAS_TORCH and WEIGHTS.is_file(), "torch or base weights missing")
class PredictParityTest(unittest.TestCase):
    """Batching and --explain must not change a single predicted score."""

    @classmethod
    def setUpClass(cls):
        import torch
        from PIL import Image

        from robustleaflab.models import RobustLeafClassifier

        cls.torch = torch
        cls.directory = tempfile.TemporaryDirectory()
        cls.path = Path(cls.directory.name) / "leaf.png"
        Image.effect_noise((320, 320), 40).convert("RGB").save(cls.path)
        cls.model = RobustLeafClassifier("ac42", ROOT / "models", ROOT / ".model-cache", "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_batch_matches_single_image(self):
        from robustleaflab.models import read_image

        image = read_image(self.path)
        single = self.model(image.unsqueeze(0))
        batched = self.model(self.torch.stack([image, image, image]))
        for row in batched:
            self.assertTrue(self.torch.allclose(single[0], row, atol=1e-5))

    def test_explain_keeps_scores_and_adds_stages(self):
        from robustleaflab.models import read_image

        image = read_image(self.path).unsqueeze(0)
        plain, trace = self.model.predict(image)
        traced, rows = self.model.predict(image, explain=True)
        self.assertIsNone(trace)
        self.assertTrue(self.torch.allclose(plain, traced, atol=1e-6))
        self.assertIn("resnet18", rows[0]["stages"])

    def test_cli_batch_of_three_with_explain(self):
        done = subprocess.run(
            [sys.executable, "-m", "robustleaflab", "predict", str(self.path), str(self.path), str(self.path),
             "--model", "ac42", "--batch-size", "2", "--explain"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        records = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(len(records), 3)
        self.assertEqual({record["label"] for record in records}, {records[0]["label"]})
        for record in records:
            self.assertIn("score_basis", record)
            self.assertIn("explain", record)


if __name__ == "__main__":
    unittest.main()
