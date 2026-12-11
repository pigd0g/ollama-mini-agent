"""Ollama Cloud chat transport, streaming, retries and timeouts.

Chat streaming talks to ``/api/chat`` directly so tool-call arguments are
normalised here. The typed Ollama client rejects string-encoded arguments
before any application code sees them; OpenAI-compatible endpoints commonly
send them that way.
"""

from __future__ import annotations

import base64
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import httpx
from ollama import Client, ResponseError

from .config import Config

ToolCall = dict[str, Any]
_STREAM_TIMEOUT = httpx.Timeout(connect=20.0, read=900.0, write=120.0, pool=60.0)
_UNPARSED = "__unparsed__"


class LLMCancelled(Exception):
    """Raised when the user cancels a turn while the model is answering."""

    def __init__(self, content: str = "", thinking: str = "") -> None:
        super().__init__("cancelled")
        self.content = content
        self.thinking = thinking


@dataclass
class ChatResult:
    content: str = ""
    thinking: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    done_reason: str = ""


def _chat_base(cfg: Config) -> str:
    raw = (cfg.ollama_host or os.environ.get("OLLAMA_HOST") or "").strip()
    if not raw:
        return "http://127.0.0.1:11434"
    if "://" in raw:
        return raw.rstrip("/")
    url = httpx.URL("http://" + raw)
    if url.port is None:
        url = url.copy_with(port=11434)
    return str(url).rstrip("/")


def _encode_image(value: Any) -> str:
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, Path):
        return base64.b64encode(value.read_bytes()).decode("ascii")
    return str(value)


def _encode_messages(messages: Iterable[dict]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for message in messages:
        item = dict(message)
        images = item.get("images")
        if images:
            item["images"] = [_encode_image(image) for image in images]
        encoded.append(item)
    return encoded


def _normalise_arguments(raw: Any) -> dict[str, Any]:
    """Accept objects and JSON strings; preserve anything else for the model."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            return {_UNPARSED: raw}
        return parsed if isinstance(parsed, dict) else {_UNPARSED: raw}
    try:
        return dict(raw)
    except (TypeError, ValueError):
        return {_UNPARSED: str(raw)}


def _normalise_tool_call(call: Any) -> ToolCall:
    if isinstance(call, dict):
        function = call.get("function") or {}
        name = function.get("name", "")
        arguments = function.get("arguments", {})
    else:
        function = getattr(call, "function", None)
        name = getattr(function, "name", "") if function is not None else ""
        arguments = getattr(function, "arguments", {}) if function is not None else {}
    return {"function": {"name": str(name), "arguments": _normalise_arguments(arguments)}}


def is_context_overflow(error: Exception) -> bool:
    if not isinstance(error, ResponseError):
        return False
    text = str(error).lower()
    return error.status_code == 400 and any(
        marker in text
        for marker in ("context length", "maximum context", "too many tokens", "too long")
    )


def _retryable(error: Exception) -> bool:
    if isinstance(error, (ConnectionError, TimeoutError, httpx.TransportError)):
        return True
    if isinstance(error, ResponseError):
        return error.status_code in {408, 429, 500, 502, 503, 504}
    return False


class _NeverCancelled:
    def is_set(self) -> bool:
        return False


def _sleep(seconds: float, cancel: Any) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if cancel.is_set():
            raise LLMCancelled()
        time.sleep(min(0.25, deadline - time.monotonic()))


class LLM:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.client = Client(
            host=cfg.ollama_host,
            timeout=httpx.Timeout(connect=20.0, read=900.0, write=120.0, pool=60.0),
        )
        self._base = _chat_base(cfg)
        self._http = httpx.Client(timeout=_STREAM_TIMEOUT)

    def close(self) -> None:
        for client in (self._http, self.client):
            try:
                client.close()
            except Exception:
                pass

    # -- metadata -----------------------------------------------------
    def model_info(self) -> dict[str, Any] | None:
        try:
            shown = self.client.show(self.cfg.model)
        except Exception:
            return None
        data: dict[str, Any] = {}
        capabilities = getattr(shown, "capabilities", None)
        if capabilities:
            data["capabilities"] = list(capabilities)
        thinking = getattr(shown, "thinking", None)
        if thinking:
            data["thinking"] = thinking
        model_info = getattr(shown, "model_info", None) or {}
        context = None
        if isinstance(model_info, dict):
            for key, value in model_info.items():
                if str(key).endswith("context_length") and isinstance(value, int):
                    context = value
                    break
        if context:
            data["context_length"] = context
        return data

    # -- chat ---------------------------------------------------------
    def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        on_delta: Callable[[str], None],
        cancel: Any,
        on_note: Callable[[str], None] | None = None,
    ) -> ChatResult:
        emitted = [False]

        def delta(text: str) -> None:
            emitted[0] = True
            on_delta(text)

        attempt = 0
        while True:
            try:
                return self._stream_once(messages, tools, delta, cancel)
            except (LLMCancelled, KeyboardInterrupt):
                raise
            except Exception as error:
                if cancel.is_set():
                    raise LLMCancelled() from error
                if emitted[0] or not _retryable(error) or attempt >= 2:
                    raise
                attempt += 1
                wait = min(2.0 * (2 ** (attempt - 1)) + random.uniform(0, 0.5), 20.0)
                if on_note is not None:
                    on_note(f"connection problem ({type(error).__name__}); retrying in {wait:.1f}s")
                _sleep(wait, cancel)

    def _payload(self, messages: list[dict], tools: list[dict] | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": _encode_messages(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if self.cfg.think is not None:
            payload["think"] = self.cfg.think
        return payload

    def _stream_once(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        on_delta: Callable[[str], None],
        cancel: Any,
    ) -> ChatResult:
        content: list[str] = []
        thinking: list[str] = []
        calls: list[ToolCall] = []
        prompt_tokens = 0
        completion_tokens = 0
        done_reason = ""
        url = f"{self._base}/api/chat"
        headers = {"Accept": "application/x-ndjson"}
        api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        with self._http.stream(
            "POST", url, json=self._payload(messages, tools), headers=headers
        ) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", errors="replace")
                raise ResponseError(body, response.status_code)
            for line in response.iter_lines():
                if cancel.is_set():
                    raise LLMCancelled("".join(content), "".join(thinking))
                text = line.strip()
                if not text:
                    continue
                try:
                    data = json.loads(text)
                except json.JSONDecodeError as error:
                    raise ResponseError(f"invalid stream line: {text[:200]}") from error
                if not isinstance(data, dict):
                    continue
                if data.get("error"):
                    raise ResponseError(str(data["error"]))
                message = data.get("message") or {}
                piece = message.get("thinking")
                if piece:
                    thinking.append(str(piece))
                piece = message.get("content")
                if piece:
                    content.append(str(piece))
                    on_delta(str(piece))
                for call in message.get("tool_calls") or []:
                    calls.append(_normalise_tool_call(call))
                if data.get("done"):
                    prompt_tokens = int(data.get("prompt_eval_count") or 0)
                    completion_tokens = int(data.get("eval_count") or 0)
                    done_reason = str(data.get("done_reason") or "")

        return ChatResult(
            content="".join(content),
            thinking="".join(thinking),
            tool_calls=calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            done_reason=done_reason,
        )

    def complete(
        self,
        messages: Iterable[dict],
        *,
        think: bool | str | None = False,
        num_predict: int | None = None,
        cancel: Any = None,
    ) -> str:
        options: dict[str, Any] = {}
        if num_predict:
            options["num_predict"] = num_predict
        attempt = 0
        while True:
            try:
                response = self.client.chat(
                    model=self.cfg.model,
                    messages=list(messages),
                    think=think,
                    stream=False,
                    options=options or None,
                )
                return str(getattr(response.message, "content", "") or "").strip()
            except (KeyboardInterrupt, LLMCancelled):
                raise
            except Exception as error:
                if cancel is not None and cancel.is_set():
                    raise LLMCancelled() from error
                if not _retryable(error) or attempt >= 2:
                    raise
                attempt += 1
                wait = min(2.0 * (2 ** (attempt - 1)) + random.uniform(0, 0.5), 20.0)
                _sleep(wait, cancel if cancel is not None else _NeverCancelled())
