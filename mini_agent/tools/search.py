"""Content search with ripgrep when available, otherwise pure Python."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .base import Tool, ToolContext, ToolError
from .files import IGNORED_FOLDERS
from .paths import is_env_file, resolve_path

MAX_FILE_BYTES = 5_000_000


class GrepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern: str = Field(min_length=1, description="Python regular expression to search for.")
    path: str = Field(
        default="",
        description="File or folder to search. Defaults to the working folder.",
    )
    glob: str = Field(
        default="",
        description="Only search files whose name matches this pattern, for example *.py.",
    )


def _display(path: Path) -> str:
    return str(path.resolve())


def _walk_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in IGNORED_FOLDERS and not name.startswith(".")
        )
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if is_env_file(path):
                continue
            files.append(path)
    return files


def _grep_with_ripgrep(pattern: str, root: Path, name_glob: str, ctx: ToolContext) -> str:
    rg = shutil.which("rg")
    if not rg:
        raise ToolError("ripgrep is not installed")
    command = [
        rg,
        "--line-number",
        "--no-heading",
        "--with-filename",
        "--color=never",
        "--max-columns=400",
        f"--max-filesize={MAX_FILE_BYTES}",
    ]
    for folder in sorted(IGNORED_FOLDERS):
        command += ["--glob", f"!**/{folder}/**"]
    command += ["--glob", "!**/.env", "--glob", "!**/.env.*"]
    if name_glob:
        command += ["--glob", name_glob]
    command += ["--regexp", pattern, "--", str(root)]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: list[str] = []
    truncated = False
    try:
        assert process.stdout is not None
        for line in process.stdout:
            if line.strip():
                lines.append(line.rstrip())
            if len(lines) >= ctx.cfg.grep_max_hits:
                truncated = True
                process.kill()
                break
    finally:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
    if process.returncode not in (0, 1, -9):
        raise ToolError("ripgrep failed")
    if not lines:
        return "No matches."
    if truncated:
        lines.append(f"[truncated at {ctx.cfg.grep_max_hits} matches]")
    return "\n".join(lines)


def _grep_python(pattern: re.Pattern[str], root: Path, name_glob: str, ctx: ToolContext) -> str:
    if root.is_file():
        targets = [root]
    else:
        targets = _walk_files(root)

    hits: list[str] = []
    truncated = False
    for path in targets:
        if is_env_file(path):
            continue
        if name_glob and not fnmatch.fnmatch(path.name, name_glob):
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            raw = path.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:8192]:
            continue
        text = raw.decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{_display(path)}:{number}: {line.strip()[:400]}")
                if len(hits) >= ctx.cfg.grep_max_hits:
                    truncated = True
                    break
        if truncated:
            break
    if not hits:
        return "No matches."
    if truncated:
        hits.append(f"[truncated at {ctx.cfg.grep_max_hits} matches]")
    return "\n".join(hits)


def grep(args: GrepInput, ctx: ToolContext) -> str:
    try:
        pattern = re.compile(args.pattern)
    except re.error as error:
        raise ToolError(f"[invalid regex] {error}") from error

    root = resolve_path(ctx.cfg, args.path or ".")
    if not root.exists():
        raise ToolError(f"[not found] {root}")
    if is_env_file(root):
        raise ToolError(
            "[blocked] .env holds credentials and is not searchable through this tool."
        )

    if root.is_dir() and shutil.which("rg"):
        try:
            return _grep_with_ripgrep(args.pattern, root, args.glob, ctx)
        except ToolError:
            pass
    return _grep_python(pattern, root, args.glob, ctx)


TOOLS = [
    Tool(
        name="grep",
        description=(
            "Search file contents with a regular expression. Returns path:line: text. "
            "Optionally filter file names with a glob such as *.py. Skips binaries, caches "
            "and dependency folders."
        ),
        parameters=GrepInput,
        function=grep,
    ),
]
