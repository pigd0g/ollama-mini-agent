"""Prompt budget estimation and tool-result trimming.

A single turn can execute dozens of tools. Per-call output caps do not bound
the prompt, so older results are shortened before each model call. The newest
results are always kept intact: the model has not read them yet.
"""

from __future__ import annotations

import json
from typing import Any

from .journal import Journal

CHARS_PER_TOKEN = 4
IMAGE_TOKENS = 1000
TRIM_KEEP_CHARS = 1500
TRIM_HEAD = 1000
TRIM_TAIL = 400
TRIM_MARKER = "\n…[older tool output trimmed to fit the context; re-run {name} if you need the rest]…\n"


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Rough token estimate for a request (about four characters per token)."""
    chars = 0
    for message in messages:
        content = message.get("content")
        if content:
            chars += len(str(content))
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments") or {}
            try:
                chars += len(json.dumps(arguments, ensure_ascii=False))
            except (TypeError, ValueError):
                chars += len(str(arguments))
        chars += len(message.get("images") or []) * IMAGE_TOKENS * CHARS_PER_TOKEN
    return chars // CHARS_PER_TOKEN


def _shorten(content: str, tool_name: str) -> str:
    return (
        content[:TRIM_HEAD]
        + TRIM_MARKER.format(name=tool_name or "the tool")
        + content[-TRIM_TAIL:]
    )


def trim_tool_results(
    messages: list[dict[str, Any]],
    budget_tokens: int,
    journal: Journal,
    *,
    keep_recent: int = 4,
) -> int:
    """Shorten older tool results until the estimate fits; return chars saved."""
    current = estimate_tokens(messages)
    if current <= budget_tokens:
        return 0

    candidates = [
        index
        for index, message in enumerate(messages)
        if message.get("role") == "tool"
        and len(str(message.get("content") or "")) > TRIM_KEEP_CHARS
    ]
    protected = set(candidates[-keep_recent:]) if keep_recent > 0 else set()

    saved = 0
    count = 0
    for index in candidates:
        if index in protected or current <= budget_tokens:
            continue
        message = messages[index]
        old = str(message.get("content") or "")
        new = _shorten(old, str(message.get("tool_name") or "tool"))
        message["content"] = new
        freed = len(old) - len(new)
        if freed <= 0:
            continue
        current -= freed // CHARS_PER_TOKEN
        saved += freed
        count += 1

    if count:
        journal.record(
            "tool_results_trimmed",
            count=count,
            chars_saved=saved,
            budget_tokens=budget_tokens,
        )
    return saved
