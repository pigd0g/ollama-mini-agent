"""Tool definitions, argument validation and execution."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..config import Config
from ..journal import Journal

# The Ollama client keeps only basic JSON Schema keywords, so nested or
# conditional schema constructs would be silently dropped. Tools therefore use
# flat parameter models and this cleaner removes everything that would be lost.
_DROP_KEYS = {
    "title",
    "default",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minLength",
    "maxLength",
    "pattern",
    "additionalProperties",
    "examples",
    "$defs",
    "$ref",
    "anyOf",
    "allOf",
    "oneOf",
}


class ToolError(Exception):
    """An expected failure. The message is returned to the model."""


def clean_schema(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clean_schema(item) for key, item in value.items() if key not in _DROP_KEYS}
    if isinstance(value, list):
        return [clean_schema(item) for item in value]
    return value


def clip_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n\n[… {omitted} characters clipped …]\n\n{text[-tail:]}"


def _validation_message(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors()[:5]:
        location = ".".join(str(part) for part in item.get("loc", ())) or "arguments"
        parts.append(f"{location}: {item.get('msg', 'invalid')}")
    return "; ".join(parts)


def _args_summary(args: Any) -> str:
    try:
        return json.dumps(args, ensure_ascii=False)[:1500]
    except (TypeError, ValueError):
        return str(args)[:1500]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: type[BaseModel]
    function: Callable[[BaseModel, "ToolContext"], str]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": clean_schema(self.parameters.model_json_schema()),
            },
        }


@dataclass
class ToolContext:
    cfg: Config
    client: Any = None
    shell: Any = None
    cancel: Any = None
    plan: Any = None
    on_plan_change: Any = None
    read_files: dict[str, tuple[int, int]] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)

    @staticmethod
    def _key(path: Path) -> str:
        return str(path.resolve())

    def mark_read(self, path: Path) -> None:
        try:
            stat = path.stat()
        except OSError:
            return
        with self.lock:
            self.read_files[self._key(path)] = (stat.st_mtime_ns, stat.st_size)

    def require_read(self, path: Path) -> None:
        with self.lock:
            record = self.read_files.get(self._key(path))
        if record is None:
            raise ToolError(
                f"[read first] Read {path} with read_file before changing it."
            )
        try:
            stat = path.stat()
        except OSError:
            return
        if (stat.st_mtime_ns, stat.st_size) != record:
            raise ToolError(
                f"[changed since read] {path} changed after you read it. Read it again."
            )

    def forget_reads(self) -> None:
        with self.lock:
            self.read_files.clear()


@dataclass(frozen=True)
class ToolOutcome:
    text: str
    ok: bool
    elapsed: float


class ToolRunner:
    def __init__(self, cfg: Config, ctx: ToolContext, journal: Journal) -> None:
        self.cfg = cfg
        self.ctx = ctx
        self.journal = journal
        from . import build_tools

        self.tools: dict[str, Tool] = {tool.name: tool for tool in build_tools()}
        if self.ctx.shell is None:
            from ..runtime import detect_shell

            self.ctx.shell = detect_shell()

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self.tools.values()]

    def describe(self) -> list[str]:
        return sorted(self.tools)

    def reset(self) -> None:
        self.ctx.forget_reads()

    def run(self, name: str, args: Any, cancel: Any = None) -> ToolOutcome:
        started = time.perf_counter()
        self.ctx.cancel = cancel

        def finish(text: str, ok: bool) -> ToolOutcome:
            elapsed = time.perf_counter() - started
            text = clip_text(str(text), self.cfg.tool_output_limit)
            self.journal.record(
                "tool",
                name=name,
                args=_args_summary(args),
                ok=ok,
                ms=round(elapsed * 1000),
                chars=len(text),
            )
            return ToolOutcome(text=text, ok=ok, elapsed=elapsed)

        tool = self.tools.get(name)
        if tool is None:
            return finish(
                f"[unknown tool] {name}. Available: {', '.join(sorted(self.tools))}.", False
            )
        if not isinstance(args, dict):
            return finish("[invalid arguments] expected a JSON object of arguments.", False)
        if "__unparsed__" in args:
            raw = str(args["__unparsed__"])
            return finish(
                "[invalid arguments] the arguments were not a JSON object: " + raw[:2000],
                False,
            )
        try:
            parsed = tool.parameters.model_validate(args)
            return finish(tool.function(parsed, self.ctx), True)
        except ValidationError as error:
            return finish("[invalid arguments] " + _validation_message(error), False)
        except ToolError as error:
            return finish(str(error), False)
        except Exception as error:  # never let a tool crash the turn
            return finish(f"[tool error] {type(error).__name__}: {error}", False)
