from __future__ import annotations

import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import pytest
from ollama import ResponseError

from mini_agent.agent import Agent
from mini_agent.budget import estimate_tokens, trim_tool_results
from mini_agent.channels.base import Reply
from mini_agent.channels.telegram import QUEUE_LIMIT, TelegramChannel, Turn
from mini_agent.config import ConfigError, env_overrides
from mini_agent.context import ContextBuilder
from mini_agent.journal import Journal
from mini_agent.llm import ChatResult
from mini_agent.session import Session
from mini_agent.tools import ToolContext, ToolRunner
from mini_agent.tools.shell import references_env_file
from mini_agent.tools.web import _direct_fetch, _url_problem


class Recorder(Reply):
    def __init__(self) -> None:
        self.text = ""
        self.finished = ""
        self.notes: list[str] = []
        self.errors: list[str] = []

    def delta(self, text: str) -> None:
        self.text += text

    def note(self, text: str) -> None:
        self.notes.append(text)

    def finish(self, text: str) -> None:
        self.finished = text

    def fail(self, text: str) -> None:
        self.errors.append(text)


class ScriptedLLM:
    def __init__(self, results: list[object]) -> None:
        self.results = list(results)
        self.calls: list[dict] = []

    def chat_stream(self, messages, tools, on_delta, cancel, on_note=None):
        self.calls.append({"messages": messages, "tools": tools})
        item = self.results.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.content:
            on_delta(item.content)
        return item

    def complete(self, messages, **kwargs) -> str:
        return "SUMMARY"

    def close(self) -> None:
        pass


class OverflowLLM(ScriptedLLM):
    def chat_stream(self, messages, tools, on_delta, cancel, on_note=None):
        self.calls.append({"messages": messages, "tools": tools})
        if len(self.calls) == 1:
            raise ResponseError("maximum context length exceeded", 400)
        on_delta("ok")
        return ChatResult(content="ok")


class FlakyLock:
    def __init__(self) -> None:
        self.calls = 0
        self.released = False

    def locked(self) -> bool:
        return True

    def acquire(self, timeout=None) -> bool:
        self.calls += 1
        if self.calls == 1:
            raise KeyboardInterrupt
        return True

    def release(self) -> None:
        self.released = True


def _agent(project, journal, llm) -> Agent:
    runner = ToolRunner(project, ToolContext(cfg=project), journal)
    session = Session(path=project.session_path, journal=journal)
    return Agent(project, llm, session, ContextBuilder(project), runner, journal)


def _tool_history(count: int, size: int) -> list[dict]:
    messages: list[dict] = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "bash", "arguments": {}}}],
        },
    ]
    for index in range(count):
        messages.append(
            {
                "role": "tool",
                "tool_name": "bash",
                "content": ("x" * size) + f"#{index}",
            }
        )
    return messages


# -- cancellation in shell commands ---------------------------------
def test_bash_cancel_stops_command(runner: ToolRunner) -> None:
    cancel = threading.Event()
    command = "Start-Sleep -Seconds 30" if os.name == "nt" else "sleep 30"

    def trigger() -> None:
        time.sleep(0.5)
        cancel.set()

    threading.Thread(target=trigger, daemon=True).start()
    started = time.monotonic()
    result = runner.run("bash", {"command": command, "timeout": 60}, cancel=cancel)
    elapsed = time.monotonic() - started

    assert "[cancelled]" in result.text
    assert elapsed < 10, "the command should be killed promptly"


def test_bash_blocks_env_file_reference(runner: ToolRunner) -> None:
    command = "Get-Content .env" if os.name == "nt" else "cat .env"
    result = runner.run("bash", {"command": command})
    assert not result.ok
    assert "[blocked]" in result.text


def test_env_file_reference_detection() -> None:
    assert references_env_file("cat .env")
    assert references_env_file("Get-Content ./.env.local")
    assert references_env_file("node --env-file .env app.js")
    assert not references_env_file("Write-Output $env:PATH")
    assert not references_env_file('node -e "console.log(process.env.HOME)"')
    assert not references_env_file("cat somefile.env")


# -- terminal lock and Ctrl+C ---------------------------------------
def test_lock_keyboard_interrupt_keeps_message(project, journal) -> None:
    agent = _agent(project, journal, ScriptedLLM([ChatResult(content="ok")]))
    agent.lock = FlakyLock()
    recorder = Recorder()

    agent.submit("hello", [], "terminal", recorder)

    assert recorder.finished == "ok"
    assert agent.lock.released is True
    assert any("waiting for the running turn" in note for note in recorder.notes)
    assert any("cancelling the running turn" in note for note in recorder.notes)
    assert not agent.cancel.is_set()


def test_new_session_survives_interrupt(project, journal) -> None:
    agent = _agent(project, journal, ScriptedLLM([]))
    agent.session.messages = [{"role": "user", "content": "old"}]
    agent.lock = FlakyLock()

    agent.new_session()

    assert agent.session.messages == []
    assert agent.lock.released is True


# -- secrets --------------------------------------------------------
def test_clean_env_removes_secret_values(project, monkeypatch) -> None:
    project.secret_values = ("supersecretvalue123",)
    monkeypatch.setenv("MYCREDS", "prefix supersecretvalue123 suffix")
    monkeypatch.setenv("HARMLESS", "keep me")

    env = project.clean_env()
    assert "MYCREDS" not in env
    assert env["HARMLESS"] == "keep me"


def test_env_file_blocked_in_file_tools(project, runner: ToolRunner) -> None:
    env_file = project.project_dir / ".env"
    env_file.write_text("OLLAMA_API_KEY=secret\n", encoding="utf-8")

    read = runner.run("read_file", {"file_path": str(env_file)})
    assert not read.ok and "[blocked]" in read.text

    write = runner.run("write_file", {"file_path": str(env_file), "content": "x"})
    assert not write.ok and "[blocked]" in write.text

    hits = runner.run("grep", {"pattern": "OLLAMA_API_KEY", "path": str(project.project_dir)})
    assert hits.text == "No matches."

    direct = runner.run("grep", {"pattern": "x", "path": str(env_file)})
    assert not direct.ok and "[blocked]" in direct.text


# -- binary reads and CRLF edits ------------------------------------
def test_binary_read_does_not_license_overwrite(project, runner: ToolRunner) -> None:
    target = project.workspace_dir / "image.png"
    target.write_bytes(b"\x89PNG\x00binary")

    read = runner.run("read_file", {"file_path": "image.png"})
    assert "[binary file]" in read.text

    write = runner.run("write_file", {"file_path": "image.png", "content": "text"})
    assert not write.ok
    assert "[read first]" in write.text


def test_edit_crlf_file_with_lf_arguments(project, runner: ToolRunner) -> None:
    target = project.workspace_dir / "windows.txt"
    target.write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")

    read = runner.run("read_file", {"file_path": "windows.txt"})
    assert "1\talpha" in read.text

    first = runner.run(
        "edit_file",
        {
            "file_path": "windows.txt",
            "old_string": "alpha\nbeta",
            "new_string": "ALPHA\nBETA",
        },
    )
    assert first.ok, first.text
    assert target.read_bytes() == b"ALPHA\r\nBETA\r\ngamma\r\n"

    second = runner.run(
        "edit_file",
        {"file_path": "windows.txt", "old_string": "gamma", "new_string": "delta\nextra"},
    )
    assert second.ok, second.text
    assert target.read_bytes() == b"ALPHA\r\nBETA\r\ndelta\r\nextra\r\n"


# -- session write debounce -----------------------------------------
def test_session_debounces_writes(project, journal) -> None:
    session = Session(path=project.session_path, journal=journal, save_interval=60)
    for index in range(100):
        session.append({"role": "user", "content": f"m{index}"})

    on_disk = json.loads(project.session_path.read_text(encoding="utf-8"))
    assert len(on_disk["messages"]) == 1, "only the first append should hit the disk"

    session.flush()
    on_disk = json.loads(project.session_path.read_text(encoding="utf-8"))
    assert len(on_disk["messages"]) == 100


# -- context budget --------------------------------------------------
def test_trim_tool_results_keeps_newest(project, journal) -> None:
    messages = _tool_history(10, 3000)
    assert estimate_tokens(messages) > 6000

    saved = trim_tool_results(messages, 6000, journal)

    assert saved > 0
    assert estimate_tokens(messages) <= 6000
    tools = [message for message in messages if message["role"] == "tool"]
    assert all(len(message["content"]) > 3000 for message in tools[-4:])
    assert any("trimmed" in message["content"] for message in tools[:-4])
    assert "tool_results_trimmed" in project.log_path.read_text(encoding="utf-8")


def test_ask_trims_before_request(project, journal) -> None:
    project.compact_at_tokens = 4000
    llm = ScriptedLLM([ChatResult(content="ok")])
    agent = _agent(project, journal, llm)
    agent.session.messages = _tool_history(10, 5000)

    agent._ask("terminal", [], Recorder())

    sent = llm.calls[0]["messages"]
    tools = [message for message in sent if message["role"] == "tool"]
    assert any("trimmed" in message["content"] for message in tools)
    assert all(len(message["content"]) > 5000 for message in tools[-4:])


def test_ask_retries_after_context_overflow(project, journal) -> None:
    project.compact_at_tokens = 100_000
    llm = OverflowLLM([])
    agent = _agent(project, journal, llm)
    agent.session.messages = _tool_history(10, 30_000)
    recorder = Recorder()

    result = agent._ask("terminal", [], recorder)

    assert result.content == "ok"
    assert len(llm.calls) == 2
    assert any("context was full" in note for note in recorder.notes)
    assert any("trimmed" in message["content"] for message in agent.session.messages if message["role"] == "tool")


# -- telegram offset and queue --------------------------------------
def _telegram(project, journal) -> TelegramChannel:
    agent = SimpleNamespace(
        busy=False,
        cancel=threading.Event(),
        new_session=lambda: None,
        status_text=lambda: "status",
        submit=lambda *args, **kwargs: None,
    )
    return TelegramChannel(project, agent, journal)


def test_telegram_offset_persists(project, journal) -> None:
    channel = _telegram(project, journal)
    channel._offset = 42
    channel._save_offset()

    again = _telegram(project, journal)
    assert again._offset == 42


def test_telegram_queue_bounded_and_stop_drains(project, journal) -> None:
    channel = _telegram(project, journal)
    sent: list[str] = []
    channel.send_message = lambda chat_id, text: sent.append(text) or 1

    for index in range(QUEUE_LIMIT):
        assert channel._enqueue_turn(Turn(chat_id=1, text=str(index)))
    assert not channel._enqueue_turn(Turn(chat_id=1, text="overflow"))
    assert any("Queue is full" in text for text in sent)

    channel._handle_command(1, "/stop")

    assert channel.agent.cancel.is_set()
    assert channel._queue.empty()
    assert any("Dropped 64 queued message(s)" in text for text in sent)


# -- SSRF ------------------------------------------------------------
def _resolver(mapping: dict[str, str]):
    def fake(host, port, *args, **kwargs):
        try:
            import ipaddress

            address = str(ipaddress.ip_address(host))
        except ValueError:
            address = mapping.get(host, mapping.get("default", "93.184.216.34"))
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port))]

    return fake


def test_private_urls_are_blocked(monkeypatch) -> None:
    monkeypatch.setattr(
        "mini_agent.tools.web.socket.getaddrinfo",
        _resolver({}),
    )
    assert _url_problem("http://127.0.0.1:8000/", allow_private=False)
    assert _url_problem("http://169.254.169.254/latest/", allow_private=False)
    assert _url_problem("http://10.0.0.5/", allow_private=False)
    assert _url_problem("file:///etc/passwd", allow_private=False)
    assert _url_problem("http://user:pass@example.com/", allow_private=False)
    assert _url_problem("http://example.com/", allow_private=True) == ""
    assert _url_problem("http://127.0.0.1:8000/", allow_private=True) == ""


def test_public_urls_are_allowed(monkeypatch) -> None:
    monkeypatch.setattr(
        "mini_agent.tools.web.socket.getaddrinfo",
        _resolver({"example.com": "93.184.216.34"}),
    )
    assert _url_problem("https://example.com/", allow_private=False) == ""


def test_direct_fetch_blocks_redirect_to_private(project, monkeypatch) -> None:
    monkeypatch.setattr(
        "mini_agent.tools.web.socket.getaddrinfo",
        _resolver({"public.test": "93.184.216.34", "internal.test": "127.0.0.1"}),
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            302, headers={"location": "http://internal.test/secret"}
        )
    )

    with pytest.raises(Exception) as info:
        _direct_fetch("https://public.test/", project, transport=transport)
    assert "not a public address" in str(info.value)


def test_direct_fetch_reads_public_html(project, monkeypatch) -> None:
    monkeypatch.setattr(
        "mini_agent.tools.web.socket.getaddrinfo",
        _resolver({"public.test": "93.184.216.34"}),
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<h1>Hello</h1>"
        )
    )

    title, content = _direct_fetch("https://public.test/", project, transport=transport)
    assert "Hello" in content


def test_direct_fetch_body_limit(project, monkeypatch) -> None:
    monkeypatch.setattr(
        "mini_agent.tools.web.socket.getaddrinfo",
        _resolver({"public.test": "93.184.216.34"}),
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=b"x" * 5_000_001,
        )
    )

    with pytest.raises(Exception) as info:
        _direct_fetch("https://public.test/", project, transport=transport)
    assert "too large" in str(info.value)


# -- settings, journal ----------------------------------------------
def test_env_overrides(monkeypatch) -> None:
    monkeypatch.setenv("MINI_AGENT_MAX_ROUNDS", "7")
    monkeypatch.setenv("MINI_AGENT_ALLOW_PRIVATE_URLS", "true")
    monkeypatch.setenv("MINI_AGENT_RESTRICT_PROJECT_WRITES", "false")
    overrides = env_overrides()
    assert overrides["max_rounds"] == 7
    assert overrides["allow_private_urls"] is True
    assert overrides["restrict_project_writes"] is False


def test_env_overrides_reject_invalid(monkeypatch) -> None:
    monkeypatch.setenv("MINI_AGENT_MAX_ROUNDS", "many")
    with pytest.raises(ConfigError):
        env_overrides()

    monkeypatch.delenv("MINI_AGENT_MAX_ROUNDS")
    monkeypatch.setenv("MINI_AGENT_ALLOW_PRIVATE_URLS", "sometimes")
    with pytest.raises(ConfigError):
        env_overrides()


def test_journal_rotates(tmp_path) -> None:
    path = tmp_path / "log.jsonl"
    journal = Journal(path, max_bytes=200)
    for index in range(20):
        journal.record("event", n=index)

    assert path.exists()
    assert path.stat().st_size <= 200
    backup = tmp_path / "log.jsonl.1"
    assert backup.exists()
    assert "event" in backup.read_text(encoding="utf-8")
