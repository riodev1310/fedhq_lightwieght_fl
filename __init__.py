"""FedHQ project package."""

from pathlib import Path
import sys

_PACKAGE_ROOT = Path(__file__).resolve().parent
if str(_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_ROOT))

__all__ = ["__version__"]

__version__ = "0.1.0"
