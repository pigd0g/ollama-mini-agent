"""Append-only JSONL journal for audit and debugging."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path


class Journal:
    def __init__(self, path: Path, max_bytes: int = 5_000_000) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    def record(self, event: str, **fields: object) -> None:
        payload = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "event": event,
            **fields,
        }
        line = json.dumps(payload, ensure_ascii=False, default=str)
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    size = self.path.stat().st_size
                except OSError:
                    size = 0
                if self.max_bytes > 0 and size + len(line) + 1 > self.max_bytes:
                    self._rotate()
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
        except OSError:
            pass

    def _rotate(self) -> None:
        backup = self.path.with_name(self.path.name + ".1")
        try:
            os.replace(self.path, backup)
        except OSError:
            pass
