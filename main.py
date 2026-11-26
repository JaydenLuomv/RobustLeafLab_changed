"""Convenience entry point.

`python main.py predict leaf.jpg` behaves exactly like `python -m robustleaflab predict leaf.jpg`,
so the project can be run without installing it and without relative-import errors.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from robustleaflab.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
