from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from utils.serialization import to_jsonable


def save_classification_report(report: dict[str, Any], path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False), encoding="utf-8")
    return str(path)
