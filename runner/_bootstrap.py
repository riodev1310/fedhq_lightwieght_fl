from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_imports() -> None:
    package_root = Path(__file__).resolve().parents[1]
    parent = package_root.parent
    for path in [package_root, parent]:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
