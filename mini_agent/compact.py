"""Context summarisation.

When a request would grow past the configured token budget, older turns are
replaced by a summary written by the model itself. The cut always falls on a
user turn, so a tool call is never separated from its results.
"""

from __future__ import annotations

import json
from typing import Any

from .config import Config
from .journal import Journal
from .llm import LLM
from .session import Session

SUMMARY_SYSTEM = """\
You maintain a compact working memory for an ongoing conversation between an
assistant and its user. Merge the previous summary and the conversation excerpt
into one updated summary.

Output only the summary, as plain Markdown. Keep exact file paths, names,
numbers and decisions. Cover:
1. What the user is working on and the overall goal.
2. Durable facts about the user, their projects and their setup.
3. Decisions made, with the reason.
4. Files and folders touched, and their current state.
5. Open threads and next steps.

Do not speculate. Omit anything you are unsure about. Keep it under 600 words."""


def _clip(text: object, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[:limit] + " […]"


def _render(messages: list[dict[str, Any]], previous: str, limit: int = 150_000) -> str:
    lines: list[str] = []
    if previous.strip():
        lines.append("[Previous summary]")
        lines.append(previous.strip())
        lines.append("")
    lines.append("[Conversation excerpt]")
    for message in messages:
        role = message.get("role")
        if role == "user":
            images = message.get("images") or []
            suffix = f" [{len(images)} image(s) attached]" if images else ""
            lines.append(f"USER: {_clip(message.get('content'), 1200)}{suffix}")
        elif role == "assistant":
            if message.get("content"):
                lines.append("ASSISTANT: " + _clip(message["content"], 1200))
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                arguments = json.dumps(function.get("arguments") or {}, ensure_ascii=False)
                lines.append(f"TOOL CALL {function.get('name')}: {_clip(arguments, 300)}")
        elif role == "tool":
            lines.append(f"TOOL RESULT [{message.get('tool_name', 'tool')}]: {_clip(message.get('content'), 300)}")
    text = "\n".join(lines)
    if len(text) > limit:
        head = text[: limit // 5]
        tail = text[-(limit * 4 // 5) :]
        omitted = len(text) - limit
        text = f"{head}\n[… {omitted} characters of older transcript omitted …]\n{tail}"
    return text


def cut_index(messages: list[dict[str, Any]], keep_turns: int) -> int:
    user_indices = [index for index, message in enumerate(messages) if message.get("role") == "user"]
    if len(user_indices) <= keep_turns:
        return 0
    return user_indices[-keep_turns]


def compact(session: Session, cfg: Config, llm: LLM, journal: Journal, cancel: Any) -> bool:
    cut = cut_index(session.messages, cfg.compact_keep_turns)
    if cut <= 0:
        return False

    old = session.messages[:cut]
    kept = session.messages[cut:]
    request = [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": _render(old, session.summary)},
    ]
    try:
        summary = llm.complete(request, think=False, num_predict=1400, cancel=cancel)
    except Exception as error:
        journal.record("compact_failed", error=f"{type(error).__name__}: {error}")
        return False
    if not summary:
        journal.record("compact_failed", error="empty summary")
        return False

    session.summary = summary
    session.messages = kept
    session.prompt_tokens = 0
    session.save()
    journal.record(
        "compact",
        dropped_messages=len(old),
        kept_messages=len(kept),
        summary_chars=len(summary),
    )
    return True
