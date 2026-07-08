from __future__ import annotations

import os
from pathlib import Path


ROOT_MARKERS = ("pyproject.toml", "cf_cracksynth")


def find_project_root(start: str | Path | None = None) -> Path:
    env_root = os.environ.get("SD_PROJECT_ROOT")
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"SD_PROJECT_ROOT does not exist: {root}")
        return root

    current = Path(start or Path.cwd()).resolve()
    if current.is_file():
        current = current.parent

    for parent in (current, *current.parents):
        if all((parent / marker).exists() for marker in ROOT_MARKERS):
            return parent
        if (parent / "pyproject.toml").exists() and (parent / "cf_cracksynth").exists():
            return parent
    raise RuntimeError(f"Could not find project root from {current}")


def resolve_project_path(path: str | Path, root: str | Path | None = None) -> Path:
    root_path = Path(root).resolve() if root else find_project_root()
    candidate = Path(path)
    if candidate.is_absolute():
        raise ValueError(f"Expected a project-relative path, got absolute path: {candidate}")
    resolved = (root_path / candidate).resolve()
    try:
        resolved.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(f"Path escapes project root: {path}") from exc
    return resolved


def to_project_relative(path: str | Path, root: str | Path | None = None) -> str:
    root_path = Path(root).resolve() if root else find_project_root()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root_path).as_posix()
    except ValueError as exc:
        raise ValueError(f"Path is outside project root: {resolved}") from exc


