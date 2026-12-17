"""Shared workspace folder and path guard for the file tools. Internal: import from tool_bag."""

from pathlib import Path

# Project root /workspace (one level above this package), same place as before the split.
WORKSPACE = Path(__file__).resolve().parent.parent / "workspace"
WORKSPACE.mkdir(exist_ok=True)


def _safe_path(name: str) -> Path:
    path = (WORKSPACE / name).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("path escapes the workspace folder")
    return path
