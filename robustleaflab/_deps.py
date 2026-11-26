"""Import the heavy third-party dependencies once, failing with an actionable message."""

try:
    import torch
    import torchvision  # noqa: F401  (imported here so the error message covers both)
except ModuleNotFoundError as missing:  # pragma: no cover - depends on the environment
    raise SystemExit(
        f"Missing dependency {missing.name!r}. Install the project requirements first:\n"
        "  python -m pip install -r requirements.txt\n"
        "or, for a CPU-only install:\n"
        "  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu"
    ) from None

__all__ = ["torch"]
