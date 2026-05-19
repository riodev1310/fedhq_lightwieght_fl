from __future__ import annotations

from pathlib import Path


def package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def repo_root() -> Path:
    return package_root().parent


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute() and p.exists():
        return p
    candidates = [
        Path.cwd() / p,
        package_root() / p,
        repo_root() / p,
        package_root().parent / p,
        package_root().parent / "run_code" / p,
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()
    return (Path.cwd() / p).resolve()
