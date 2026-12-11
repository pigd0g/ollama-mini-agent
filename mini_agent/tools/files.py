"""File tools: read, write, edit and list folders."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .base import Tool, ToolContext, ToolError
from .paths import atomic_write_text, display_path, is_env_file, resolve_path, write_path

IGNORED_FOLDERS = {
    ".git",
    ".runtime",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".idea",
    ".vscode",
    "__pycache__",
    "node_modules",
    "venv",
    "dist",
    "build",
}


class ReadFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str = Field(
        min_length=1,
        description="File to read. Relative paths resolve against the working folder.",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="First line to read, 1-based. 0 or omitted starts at line 1.",
    )
    limit: int = Field(
        default=0,
        ge=0,
        description="Maximum number of lines. 0 or omitted reads until the output limit.",
    )


class WriteFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str = Field(
        min_length=1,
        description="File to create or overwrite. Relative paths resolve against the working folder.",
    )
    content: str = Field(description="Full file content.")


class EditFileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_path: str = Field(min_length=1, description="File to change.")
    old_string: str = Field(
        description="Exact text to replace, copied from the file. Line-number prefixes are display only."
    )
    new_string: str = Field(description="Replacement text.")
    replace_all: bool = Field(
        default=False,
        description="Replace every occurrence. Leave false when the text appears once.",
    )

    @model_validator(mode="after")
    def _sensible(self) -> "EditFileInput":
        if self.old_string == self.new_string:
            raise ValueError("old_string and new_string are identical")
        return self


class ListDirectoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(default="", description="Folder to list. Defaults to the working folder.")
    depth: int = Field(default=2, ge=1, le=6, description="Folder levels to show.")


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def read_file(args: ReadFileInput, ctx: ToolContext) -> str:
    path = resolve_path(ctx.cfg, args.file_path)
    if is_env_file(path):
        raise ToolError(
            "[blocked] .env holds credentials and is not readable through this tool. "
            "Read it yourself in a terminal."
        )
    if not path.exists():
        raise ToolError(f"[not found] {path}")
    if path.is_dir():
        raise ToolError(f"[not a file] {path} is a folder. Use list_directory instead.")
    try:
        size = path.stat().st_size
    except OSError as error:
        raise ToolError(f"[read failed] {error}") from error
    if size > ctx.cfg.read_max_bytes and not (args.offset or args.limit):
        raise ToolError(
            f"[too large] {display_path(ctx.cfg, path)} is {size} bytes. "
            "Use offset and limit, or grep to find the part you need."
        )
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ToolError(f"[read failed] {error}") from error
    if b"\x00" in raw[:8192]:
        return f"[binary file] {display_path(ctx.cfg, path)} ({size} bytes). Use the shell to inspect it."

    text = raw.decode("utf-8", errors="replace")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    total = len(lines)
    if total == 0:
        ctx.mark_read(path)
        return f"[empty file] {display_path(ctx.cfg, path)}"

    start = (args.offset or 1) - 1
    if start >= total:
        raise ToolError(f"[offset out of range] {display_path(ctx.cfg, path)} has {total} lines.")
    limit = args.limit or total
    rendered: list[str] = []
    characters = 0
    last = start
    for index in range(start, min(total, start + limit)):
        row = f"{index + 1:>6}\t{lines[index]}"
        if rendered and characters + len(row) > ctx.cfg.read_limit:
            break
        rendered.append(row)
        characters += len(row) + 1
        last = index + 1
    ctx.mark_read(path)

    body = "\n".join(rendered)
    if last < total:
        body += (
            f"\n\n[lines {start + 1}-{last} of {total}; "
            f"continue with offset={last + 1}]"
        )
    return body


def write_file(args: WriteFileInput, ctx: ToolContext) -> str:
    path = write_path(ctx.cfg, args.file_path)
    existed = path.is_file()
    if existed:
        ctx.require_read(path)
    atomic_write_text(path, args.content)
    ctx.mark_read(path)
    verb = "Overwrote" if existed else "Created"
    return (
        f"{verb} {display_path(ctx.cfg, path)} "
        f"({_line_count(args.content)} lines, {len(args.content)} chars)."
    )


def _match_old_string(text: str, old: str) -> str | None:
    """Return the exact variant that appears in the file, tolerating line endings."""
    if old in text:
        return old
    if "\r\n" in text and "\n" in old:
        candidate = old.replace("\r\n", "\n").replace("\n", "\r\n")
        if candidate != old and candidate in text:
            return candidate
    return None


def edit_file(args: EditFileInput, ctx: ToolContext) -> str:
    path = write_path(ctx.cfg, args.file_path)
    shown = display_path(ctx.cfg, path)

    if not path.exists():
        if args.old_string:
            raise ToolError(
                f"[not found] {shown} does not exist. Pass an empty old_string to create it."
            )
        atomic_write_text(path, args.new_string)
        ctx.mark_read(path)
        return f"Created {shown} ({_line_count(args.new_string)} lines)."

    if not args.old_string:
        raise ToolError(
            f"[invalid edit] {shown} exists. Pass the text to replace, or use write_file to replace it entirely."
        )

    ctx.require_read(path)
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            text = handle.read()
    except UnicodeDecodeError as error:
        raise ToolError(
            f"[encoding] {shown} is not valid UTF-8; edit_file only writes UTF-8 text."
        ) from error

    matched = _match_old_string(text, args.old_string)
    if matched is None:
        raise ToolError(
            f"[not found] old_string does not appear in {shown}. "
            "Read the file and copy the exact text; line-number prefixes are display only."
        )

    replacement = args.new_string
    if "\r\n" in text and "\n" in replacement:
        # The model sent LF text and the file uses CRLF; keep the file's style.
        replacement = replacement.replace("\r\n", "\n").replace("\n", "\r\n")

    count = text.count(matched)
    if count > 1 and not args.replace_all:
        raise ToolError(
            f"[ambiguous] old_string appears {count} times in {shown}. "
            "Add surrounding text or set replace_all=true."
        )

    start_line = text.count("\n", 0, text.find(matched)) + 1
    updated = text.replace(matched, replacement, -1 if args.replace_all else 1)
    atomic_write_text(path, updated)
    ctx.mark_read(path)

    changed = count if args.replace_all else 1
    echo_lines = replacement.split("\r\n") if "\r\n" in replacement else replacement.split("\n")
    echo_lines = [line.rstrip("\r") for line in echo_lines[:20]]
    echo = "\n".join(
        f"{start_line + index:>6}\t{line}" for index, line in enumerate(echo_lines)
    )
    more = ""
    if len(replacement.splitlines()) > 20:
        more = f"\n[showing 20 of {_line_count(replacement)} changed lines]"
    body = f"\n{echo}{more}" if echo else ""
    return f"Replaced {changed} occurrence(s) in {shown} (from line {start_line}).{body}"


def list_directory(args: ListDirectoryInput, ctx: ToolContext) -> str:
    root = resolve_path(ctx.cfg, args.path)
    if not root.exists():
        raise ToolError(f"[not found] {root}")
    if not root.is_dir():
        return f"{display_path(ctx.cfg, root)} is a file ({root.stat().st_size} bytes)."

    lines: list[str] = []
    count = 0
    limit = 400
    truncated = False

    def walk(folder: Path, prefix: str, level: int) -> None:
        nonlocal count, truncated
        if truncated:
            return
        try:
            entries = sorted(
                folder.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())
            )
        except OSError:
            return
        for entry in entries:
            if entry.name in IGNORED_FOLDERS:
                continue
            if count >= limit:
                truncated = True
                return
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{prefix}{entry.name}{suffix}")
            count += 1
            if entry.is_dir() and level < args.depth:
                walk(entry, prefix + "  ", level + 1)

    walk(root, "", 1)
    header = f"{display_path(ctx.cfg, root)}/"
    body = "\n".join(lines) if lines else "(empty)"
    note = f"\n[… truncated at {limit} entries]" if truncated else ""
    return f"{header}\n{body}{note}"


TOOLS = [
    Tool(
        name="read_file",
        description=(
            "Read a UTF-8 text file and return numbered lines. The numbers are display only: "
            "never copy them into edit_file. Use offset and limit for large files. "
            "Relative paths resolve against the working folder."
        ),
        parameters=ReadFileInput,
        function=read_file,
    ),
    Tool(
        name="write_file",
        description=(
            "Create a new file or overwrite one. Existing files must be read first. "
            "Parent folders are created automatically. Files created by the assistant belong "
            "in the working folder."
        ),
        parameters=WriteFileInput,
        function=write_file,
    ),
    Tool(
        name="edit_file",
        description=(
            "Replace an exact string in a file. old_string must match the file byte for byte, "
            "including indentation, and must appear once unless replace_all is true. "
            "Read the file first. Pass an empty old_string to create a missing file."
        ),
        parameters=EditFileInput,
        function=edit_file,
    ),
    Tool(
        name="list_directory",
        description=(
            "List a folder tree. Skips caches and dependency folders. "
            "Relative paths resolve against the working folder."
        ),
        parameters=ListDirectoryInput,
        function=list_directory,
    ),
]
