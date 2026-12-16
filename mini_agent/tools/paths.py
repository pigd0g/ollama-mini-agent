"""Path resolution and the workspace write boundary."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..fileio import atomic_write_bytes, atomic_write_text
from .base import ToolError

__all__ = [
    "resolve_path",
    "write_path",
    "is_within",
    "display_path",
    "is_env_file",
    "atomic_write_text",
    "atomic_write_bytes",
]


def is_env_file(path: Path) -> bool:
    name = path.name.lower()
    return name == ".env" or name.startswith(".env.")


def resolve_path(cfg: Config, raw: str) -> Path:
    value = (raw or "").strip()
    path = Path(value).expanduser() if value else cfg.workspace_dir
    if not path.is_absolute():
        path = cfg.workspace_dir / path
    return path.resolve()


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (ValueError, OSError):
        return False
    return True


def write_path(cfg: Config, raw: str) -> Path:
    path = resolve_path(cfg, raw)
    if is_env_file(path):
        raise ToolError(
            "[blocked] .env holds credentials. Edit it yourself in a terminal."
        )
    if (
        cfg.restrict_project_writes
        and is_within(path, cfg.project_dir)
        and not is_within(path, cfg.workspace_dir)
    ):
        raise ToolError(
            f"[blocked] {path} is inside the project folder. "
            f"Create and edit files in the working folder ({cfg.workspace_dir}) instead. "
            "Set MINI_AGENT_RESTRICT_PROJECT_WRITES=false to allow writing there."
        )
    return path


def display_path(cfg: Config, path: Path) -> str:
    try:
        return str(Path("workspace") / path.resolve().relative_to(cfg.workspace_dir))
    except (ValueError, OSError):
        pass
    try:
        return str(path.resolve().relative_to(cfg.project_dir))
    except (ValueError, OSError):
        return str(path)
