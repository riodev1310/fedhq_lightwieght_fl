from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    box = {"elapsed": 0.0}
    start = time.time()
    try:
        yield box
    finally:
        box["elapsed"] = time.time() - start
