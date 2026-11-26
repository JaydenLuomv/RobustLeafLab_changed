"""Rebuild release-manifest.json as a per-release (format 2) inventory.

The v0.1.0 ZIP assets cannot be re-hashed here (they are large binaries that are
not stored in the repository), so they are carried over verbatim from the
previous manifest. Everything that *is* in the repository -- the six v0.2.0
directional heads and their manifest -- is re-hashed from disk on every run.

Usage:
    python tools/build_release_manifest.py [--check]

--check verifies the manifest on disk is exactly what this script would write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADS = ROOT / "robustleaflab" / "directional_weights"
MANIFEST = ROOT / "release-manifest.json"
LATEST = "v0.2.0"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def head_entries() -> list[dict]:
    settings = json.loads((HEADS / "manifest.json").read_text(encoding="utf-8"))
    entries = []
    for card in settings["heads"]:
        seed = card["seed"]
        rescue, subtype = card["early_rescue"], card["subtype"]
        entries.append(
            {
                "file": rescue["file"],
                "path": f"robustleaflab/directional_weights/{rescue['file']}",
                "sha256": sha256(HEADS / rescue["file"]),
                "bytes": (HEADS / rescue["file"]).stat().st_size,
                "seed": seed,
                "role": "early_rescue_vote",
                "threshold": rescue["threshold"],
                "gap": rescue["gap"],
                "epoch": rescue["epoch"],
            }
        )
        entries.append(
            {
                "file": subtype["file"],
                "path": f"robustleaflab/directional_weights/{subtype['file']}",
                "sha256": sha256(HEADS / subtype["file"]),
                "bytes": (HEADS / subtype["file"]).stat().st_size,
                "seed": seed,
                "role": "subtype_vote",
                "early_threshold": subtype["early_threshold"],
                "late_threshold": subtype["late_threshold"],
                "gap": subtype["gap"],
                "epoch": subtype["epoch"],
            }
        )
    return entries


def legacy_assets() -> list[dict]:
    previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if previous.get("format") == 2:
        return next(r for r in previous["releases"] if r["version"] == "v0.1.0")["assets"]
    if previous.get("version") != "v0.1.0":
        raise SystemExit("Legacy manifest must describe v0.1.0 to be migrated")
    return previous["assets"]


def build() -> dict:
    assets = legacy_assets()
    core = next((a for a in assets if a["asset"] == "robustleaflab-core.zip"), None)
    if core is None:
        raise SystemExit("Legacy manifest has no robustleaflab-core.zip asset")
    entries = head_entries()
    settings_version = json.loads((HEADS / "manifest.json").read_text(encoding="utf-8"))["version"]
    return {
        "format": 2,
        "latest": settings_version,
        "note": "Each entry below is a separate release. Files listed under "
                "'bundled' ship inside the source tree; files listed under the "
                "v0.1.0 release are published as ZIP assets.",
        "releases": [
            {
                "version": "v0.1.0",
                "tag": "v0.1.0",
                "assets": assets,
            },
            {
                "version": settings_version,
                "tag": settings_version,
                "requires": {
                    "asset": core["asset"],
                    "sha256": core["sha256"],
                    "bytes": core["bytes"],
                    "reason": "Base ResNet18 checkpoints, DINOv2 subtype/health heads "
                              "and the v0.1.0 early-review head are loaded from the "
                              "core archive; this release adds the directional heads only.",
                },
                "assets": [],
                "bundled": {
                    "asset": "robustleaflab-directional-heads",
                    "path": "robustleaflab/directional_weights",
                    "manifest": "robustleaflab/directional_weights/manifest.json",
                    "manifest_sha256": sha256(HEADS / "manifest.json"),
                    "files": entries,
                },
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the file on disk differs")
    args = parser.parse_args()
    text = json.dumps(build(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        current = MANIFEST.read_text(encoding="utf-8") if MANIFEST.is_file() else ""
        if current != text:
            sys.exit("release-manifest.json is out of date; rerun tools/build_release_manifest.py")
        print("release-manifest.json is up to date")
        return
    MANIFEST.write_text(text, encoding="utf-8")
    data = json.loads(text)
    for release in data["releases"]:
        bundled = len(release.get("bundled", {}).get("files", []))
        print(f"{release['version']}: {len(release['assets'])} assets, {bundled} bundled files")


if __name__ == "__main__":
    main()
