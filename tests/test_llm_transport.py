from __future__ import annotations

import json
import threading

import httpx
import pytest
from ollama import ResponseError

from mini_agent.llm import LLM, LLMCancelled, _normalise_arguments
from mini_agent.tools import ToolContext, ToolRunner


def _stream(*chunks: dict) -> bytes:
    return ("\n".join(json.dumps(chunk) for chunk in chunks) + "\n").encode("utf-8")


def _llm(project, handler) -> LLM:
    llm = LLM(project)
    llm._http = httpx.Client(transport=httpx.MockTransport(handler))
    return llm


def _cancel() -> threading.Event:
    return threading.Event()


def test_stream_content_tool_calls_and_usage(project, monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_API_KEY", "test-key")
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization", "")
        seen["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_stream(
                {"message": {"role": "assistant", "content": "Hel"}, "done": False},
                {"message": {"role": "assistant", "content": "lo"}, "done": False},
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "bash", "arguments": {"command": "ls"}}}
                        ],
                    },
                    "done": False,
                },
                {
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "prompt_eval_count": 12,
                    "eval_count": 3,
                    "done_reason": "stop",
                },
            ),
            headers={"Content-Type": "application/x-ndjson"},
        )

    llm = _llm(project, handler)
    deltas: list[str] = []
    result = llm.chat_stream(
        [{"role": "user", "content": "hi"}],
        [
            {
                "type": "function",
                "function": {"name": "bash", "description": "run", "parameters": {"type": "object"}},
            }
        ],
        deltas.append,
        _cancel(),
    )

    assert "".join(deltas) == result.content == "Hello"
    assert result.tool_calls == [{"function": {"name": "bash", "arguments": {"command": "ls"}}}]
    assert result.prompt_tokens == 12 and result.completion_tokens == 3
    assert seen["auth"] == "Bearer test-key"
    assert seen["payload"]["model"] == project.model
    assert seen["payload"]["stream"] is True
    assert seen["payload"]["tools"][0]["function"]["name"] == "bash"


def test_stream_accepts_json_string_arguments(project) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_stream(
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "bash",
                                    "arguments": '{"command": "ls -la"}',
                                }
                            }
                        ],
                    },
                    "done": True,
                }
            ),
        )

    result = _llm(project, handler).chat_stream(
        [{"role": "user", "content": "go"}], None, lambda text: None, _cancel()
    )
    assert result.tool_calls[0]["function"]["arguments"] == {"command": "ls -la"}


def test_stream_preserves_unparsable_arguments(project, journal) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_stream(
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"function": {"name": "bash", "arguments": "not-json at all"}}
                        ],
                    },
                    "done": True,
                }
            ),
        )

    result = _llm(project, handler).chat_stream(
        [{"role": "user", "content": "go"}], None, lambda text: None, _cancel()
    )
    arguments = result.tool_calls[0]["function"]["arguments"]
    assert arguments == {"__unparsed__": "not-json at all"}

    runner = ToolRunner(project, ToolContext(cfg=project), journal)
    outcome = runner.run("bash", arguments)
    assert not outcome.ok
    assert "not a JSON object" in outcome.text
    assert "not-json at all" in outcome.text


def test_stream_cancellation_keeps_partial_text(project) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_stream(
                {"message": {"role": "assistant", "content": "first"}, "done": False},
                {"message": {"role": "assistant", "content": "second"}, "done": False},
            ),
        )

    cancel = _cancel()

    def on_delta(text: str) -> None:
        cancel.set()

    with pytest.raises(LLMCancelled) as info:
        _llm(project, handler).chat_stream(
            [{"role": "user", "content": "go"}], None, on_delta, cancel
        )
    assert info.value.content == "first"


def test_stream_http_error_is_response_error(project) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=b'{"error": "bad request"}')

    with pytest.raises(ResponseError) as info:
        _llm(project, handler).chat_stream(
            [{"role": "user", "content": "go"}], None, lambda text: None, _cancel()
        )
    assert info.value.status_code == 400


def test_argument_normalisation() -> None:
    assert _normalise_arguments(None) == {}
    assert _normalise_arguments("") == {}
    assert _normalise_arguments({"a": 1}) == {"a": 1}
    assert _normalise_arguments('{"a": 1}') == {"a": 1}
    assert _normalise_arguments("[]") == {"__unparsed__": "[]"}
    assert _normalise_arguments("nope") == {"__unparsed__": "nope"}
