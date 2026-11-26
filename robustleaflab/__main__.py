"""Command-line inference for the RobustLeafLab release models."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from ._deps import torch
from .backbone import prepare
from .models import CLASSES, MODEL_NAMES, ROOT, RobustLeafClassifier, read_image


SCORE_BASIS = "relative margin; healthy is fixed at 0 and is not a probability"


def predict_records(model, paths, batch_size, explain=False):
    """Return (records, failures): one JSON-ready record per image, in input order."""
    records, failures = [], 0
    for start in range(0, len(paths), batch_size):
        chunk = paths[start : start + batch_size]
        loaded, slots, slot_data = [], [], {}
        for offset, path in enumerate(chunk):
            try:
                loaded.append(read_image(path))
                slots.append(offset)
            except OSError as error:
                slot_data[offset] = f"{type(error).__name__}: {error}"
        if loaded:
            scores, trace = model.predict(torch.stack(loaded), explain=explain)
            scores = scores.cpu()
            for index, offset in enumerate(slots):
                record = {
                    "image": str(chunk[offset]),
                    "model": model.name,
                    "label": CLASSES[int(scores[index].argmax())],
                    "decision_scores": dict(zip(CLASSES, scores[index].tolist())),
                    "score_basis": SCORE_BASIS,
                }
                if trace is not None:
                    record["explain"] = trace[index]
                slot_data[offset] = record
        for offset in range(len(chunk)):
            entry = slot_data[offset]
            if isinstance(entry, str):
                failures += 1
                entry = {"image": str(chunk[offset]), "model": model.name, "error": entry}
            records.append(entry)
    return records, failures


def main():
    parser = argparse.ArgumentParser(prog="robustleaflab", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    predict = commands.add_parser("predict", help="Predict the labels of leaf images")
    predict.add_argument("images", type=Path, nargs="+")
    predict.add_argument("--model", choices=MODEL_NAMES, default="current")
    predict.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    predict.add_argument("--models-dir", type=Path, default=ROOT / "models")
    predict.add_argument("--cache-dir", type=Path, default=ROOT / ".model-cache")
    predict.add_argument("--batch-size", type=int, default=8, help="images per forward pass (default 8)")
    predict.add_argument("--explain", action="store_true", help="add per-stage scores and directional votes")
    fetch = commands.add_parser("fetch-backbone", help="Cache the official pinned DINOv2 files")
    fetch.add_argument("--cache-dir", type=Path, default=ROOT / ".model-cache")
    commands.add_parser("list-models", help="List runnable model names")
    args = parser.parse_args()
    if args.command == "list-models":
        print("\n".join(MODEL_NAMES))
        return
    try:
        if args.command == "fetch-backbone":
            prepare(args.cache_dir)
            print("DINOv2 files verified.")
            return
        if args.batch_size < 1:
            raise ValueError("--batch-size must be at least 1")
        device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is unavailable")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        model = RobustLeafClassifier(args.model, args.models_dir, args.cache_dir, device)
        records, failures = predict_records(model, args.images, args.batch_size, args.explain)
        for record in records:
            print(json.dumps(record, ensure_ascii=False))
        if failures:
            print(f"{failures} of {len(args.images)} images could not be read", file=sys.stderr)
            sys.exit(1)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
