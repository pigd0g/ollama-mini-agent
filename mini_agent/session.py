"""Conversation state, persisted to disk with debounced writes."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .journal import Journal

INTERRUPTED = "[interrupted] No result was recorded for this call."


def repair(messages: list[dict]) -> list[dict]:
    """Make sure every tool call has a result and there are no orphan results."""
    repaired: list[dict] = []
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        index += 1
        if not isinstance(message, dict) or not message.get("role"):
            continue
        if message["role"] == "tool":
            # A tool result with no matching call is unusable.
            continue
        repaired.append(message)
        calls = message.get("tool_calls") if message["role"] == "assistant" else None
        if not calls:
            continue
        results = 0
        while results < len(calls) and index < total and messages[index].get("role") == "tool":
            repaired.append(messages[index])
            results += 1
            index += 1
        while results < len(calls):
            function = (calls[results] or {}).get("function") or {}
            repaired.append(
                {
                    "role": "tool",
                    "tool_name": str(function.get("name") or "tool"),
                    "content": INTERRUPTED,
                }
            )
            results += 1
    return repaired


@dataclass
class Session:
    path: Path
    journal: Journal
    messages: list[dict] = field(default_factory=list)
    summary: str = ""
    prompt_tokens: int = 0
    plan: dict | None = None
    save_interval: float = 1.0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _dirty: bool = False
    _last_save: float = 0.0

    @classmethod
    def load(cls, path: Path, journal: Journal) -> "Session":
        session = cls(path=path, journal=journal)
        if not path.is_file():
            return session
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            journal.record("session_load_failed", error=str(exc))
            try:
                path.replace(path.with_name(path.name + ".bad"))
            except OSError:
                pass
            return session
        messages = data.get("messages")
        if isinstance(messages, list):
            session.messages = repair(messages)
        summary = data.get("summary")
        if isinstance(summary, str):
            session.summary = summary
        tokens = data.get("prompt_tokens")
        if isinstance(tokens, int) and tokens >= 0:
            session.prompt_tokens = tokens
        plan = data.get("plan")
        if isinstance(plan, dict):
            session.plan = plan
        return session

    def flush(self) -> None:
        """Write the current state synchronously."""
        payload = {
            "version": 1,
            "summary": self.summary,
            "prompt_tokens": self.prompt_tokens,
            "plan": self.plan,
            "messages": self.messages,
        }
        try:
            with self._lock:
                text = json.dumps(payload, ensure_ascii=False, indent=1)
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.path.with_name(self.path.name + ".tmp")
                temporary.write_text(text, encoding="utf-8")
                os.replace(temporary, self.path)
                self._dirty = False
                self._last_save = time.monotonic()
        except OSError as exc:
            self.journal.record("session_save_failed", error=str(exc))

    # The explicit save points keep the old name.
    def save(self) -> None:
        self.flush()

    def _save_if_due(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            due = time.monotonic() - self._last_save >= self.save_interval
        if due:
            self.flush()

    def append(self, message: dict) -> None:
        with self._lock:
            self.messages.append(message)
            self._dirty = True
        self._save_if_due()

    def extend(self, messages: list[dict]) -> None:
        with self._lock:
            self.messages.extend(messages)
            self._dirty = True
        self._save_if_due()

    def set_plan(self, plan: dict | None) -> None:
        with self._lock:
            self.plan = plan
            self._dirty = True
        self._save_if_due()

    def clear(self) -> None:
        with self._lock:
            self.messages.clear()
            self.summary = ""
            self.prompt_tokens = 0
            self.plan = None
            self._dirty = True
        self.flush()
        self.journal.record("session_cleared")

    def count(self) -> int:
        with self._lock:
            return len(self.messages)
