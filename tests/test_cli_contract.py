"""CLI contract tests that run without torch installed.

``robustleaflab.__main__`` imports torch, torchvision and the model stack at
module load time, so on a machine without them the CLI cannot be imported at
all. These tests inject lightweight stand-ins for ``torch`` and
``robustleaflab.models`` so the argument handling, batching, error handling and
JSON contract can still be exercised. They are skipped when real torch is
available, where ``tests/test_runtime.py`` covers the same contract end to end.
"""

import contextlib
import importlib
import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# These tests stub torch, so they run whether or not torch is installed.
CLASSES = ("healthy", "early_blight", "late_blight")


def scores_for(path):
    name = str(path).lower()
    if "healthy" in name:
        return [3.0, 0.0, 0.0]
    if "early" in name:
        return [0.0, 3.0, 1.0]
    if "late" in name:
        return [0.0, 1.0, 3.0]
    return [1.0, 1.0, 1.0]


class Row:
    def __init__(self, values):
        self.values = values

    def argmax(self):
        return max(range(len(self.values)), key=self.values.__getitem__)

    def tolist(self):
        return list(self.values)


class Scores:
    def __init__(self, rows):
        self.rows = rows

    def cpu(self):
        return self

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return Row(self.rows[index])


@contextlib.contextmanager
def offline_cli(calls):
    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_stub.get_num_threads = lambda: 4
    torch_stub.set_num_threads = lambda count: None
    torch_stub.stack = lambda items: list(items)

    models = types.ModuleType("robustleaflab.models")
    models.CLASSES = CLASSES
    models.MODEL_NAMES = ("current", "ac42")
    models.ROOT = ROOT

    def read_image(path):
        if "missing" in str(path):
            raise OSError("cannot identify image file")
        return str(path)

    class StubClassifier:
        def __init__(self, name, models_dir, cache_dir, device):
            self.name = name

        def predict(self, images, explain=False):
            calls.append(len(images))
            rows = [scores_for(path) for path in images]
            trace = None
            if explain:
                trace = [{"stages": {"final": dict(zip(CLASSES, row))}} for row in rows]
            return Scores(rows), trace

    models.read_image = read_image
    models.RobustLeafClassifier = StubClassifier

    guarded = (
        "torch",
        "torchvision",
        "robustleaflab.models",
        "robustleaflab.backbone",
        "robustleaflab._deps",
        "robustleaflab.__main__",
    )
    saved = {key: sys.modules.get(key) for key in guarded}
    sys.modules["torch"] = torch_stub
    sys.modules["torchvision"] = types.ModuleType("torchvision")
    sys.modules["robustleaflab.models"] = models
    for key in ("robustleaflab.backbone", "robustleaflab._deps", "robustleaflab.__main__"):
        sys.modules.pop(key, None)
    try:
        yield importlib.import_module("robustleaflab.__main__")
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def run(module, argv):
    out = io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), mock.patch.object(sys, "argv", ["robustleaflab", *argv]):
        try:
            module.main()
        except SystemExit as stopped:
            code = stopped.code if isinstance(stopped.code, int) else 1
    return out.getvalue(), code


class OfflineCliTest(unittest.TestCase):
    def test_one_record_per_image_in_input_order(self):
        calls = []
        with offline_cli(calls) as module:
            out, code = run(module, ["predict", "a_healthy.jpg", "b_early.jpg", "c_late.jpg"])
        records = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 0)
        self.assertEqual(len(records), 3)
        self.assertEqual([r["label"] for r in records], ["healthy", "early_blight", "late_blight"])
        self.assertEqual([r["image"] for r in records], ["a_healthy.jpg", "b_early.jpg", "c_late.jpg"])

    def test_batch_size_controls_forward_calls(self):
        calls = []
        with offline_cli(calls) as module:
            run(module, ["predict", *[f"img{i}_healthy.jpg" for i in range(5)], "--batch-size", "2"])
        self.assertEqual(calls, [2, 2, 1])

    def test_default_scores_keep_the_documented_shape(self):
        calls = []
        with offline_cli(calls) as module:
            out, _ = run(module, ["predict", "a_healthy.jpg"])
        record = json.loads(out)
        self.assertEqual(set(record), {"image", "model", "label", "decision_scores", "score_basis"})
        self.assertEqual(set(record["decision_scores"]), set(CLASSES))
        self.assertIn("relative margin", record["score_basis"])
        for value in record["decision_scores"].values():
            self.assertIsInstance(value, float)

    def test_unreadable_image_reports_error_in_place(self):
        calls = []
        with offline_cli(calls) as module:
            out, code = run(module, ["predict", "a_healthy.jpg", "missing.jpg", "c_late.jpg", "--batch-size", "1"])
        records = [json.loads(line) for line in out.splitlines()]
        self.assertEqual(code, 1)
        self.assertEqual(len(records), 3)
        self.assertEqual(records[1]["image"], "missing.jpg")
        self.assertIn("error", records[1])
        self.assertEqual(records[2]["label"], "late_blight")

    def test_explain_adds_a_trace_without_changing_the_label(self):
        calls = []
        with offline_cli(calls) as module:
            plain, _ = run(module, ["predict", "b_early.jpg"])
            explained, _ = run(module, ["predict", "b_early.jpg", "--explain"])
        self.assertEqual(json.loads(plain)["label"], json.loads(explained)["label"])
        self.assertIn("explain", json.loads(explained))
        self.assertIn("stages", json.loads(explained)["explain"])

    def test_version_and_list_models(self):
        calls = []
        with offline_cli(calls) as module:
            version, code = run(module, ["--version"])
            listed, _ = run(module, ["list-models"])
        self.assertEqual(code, 0)
        self.assertIn("0.2.0", version)
        self.assertEqual(listed.split(), ["current", "ac42"])

    def test_batch_size_below_one_is_rejected(self):
        calls = []
        with offline_cli(calls) as module:
            _, code = run(module, ["predict", "a_healthy.jpg", "--batch-size", "0"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
