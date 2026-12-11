from __future__ import annotations

import threading
from io import StringIO
from types import SimpleNamespace

from mini_agent.channels.terminal import TerminalChannel
from mini_agent.config import Config
from mini_agent.render import build_console


class FakeAgent:
    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.calls: list[str] = []
        self.session = SimpleNamespace(count=lambda: 0)

    def new_session(self) -> None:
        self.calls.append("new")

    def status_text(self) -> str:
        return "status-line"

    def submit(self, *args, **kwargs) -> None:
        self.calls.append("submit")


def _channel(project: Config, width: int = 70) -> tuple[TerminalChannel, StringIO]:
    buffer = StringIO()
    console = build_console(file=buffer, width=width, force_terminal=False)
    return TerminalChannel(project, FakeAgent(), None, console=console), buffer


def test_terminal_commands(project: Config) -> None:
    channel, buffer = _channel(project)
    agent = channel.agent

    assert channel._command("/help") is True
    assert channel._command("/status") is True
    assert channel._command("/new") is True
    assert agent.calls == ["new"]
    assert channel._command("/stop") is True
    assert agent.cancel.is_set()
    assert channel._command("/exit") is False
    assert channel._command("/quit") is False
    assert channel._command("/nope") is True

    text = buffer.getvalue()
    assert "New session started." in text
    assert "status-line" in text
    assert "Unknown command" in text


def test_terminal_reply_streams(project: Config) -> None:
    channel, buffer = _channel(project)
    reply = channel.once_reply()
    reply.delta("# hello\n\nwith `code`")
    reply.finish("# hello\n\nwith `code`")

    text = buffer.getvalue()
    assert "hello" in text and "with code" in text
    assert "#" not in text and "`" not in text


def test_terminal_note_between_rounds(project: Config) -> None:
    channel, buffer = _channel(project)
    reply = channel.once_reply()
    reply.delta("first part")
    reply.note("bash: ls · ok")
    reply.delta("second part")
    reply.finish("second part")

    text = buffer.getvalue()
    assert "first part" in text
    assert "second part" in text
    assert text.index("first part") < text.index("bash: ls") < text.index("second part")


def test_mirror_renders_telegram_turn(project: Config) -> None:
    channel, buffer = _channel(project)
    mirror = channel.mirror

    mirror.incoming("telegram", "look at **this**", 1)
    mirror.begin_round()
    mirror.delta("reply with `code`")
    mirror.finish("reply with `code`")

    text = buffer.getvalue()
    assert "[telegram]" in text
    # the user's own message is shown verbatim; the reply is rendered
    assert "look at **this**" in text
    assert text.count("reply with code") == 1
    reply_part = text.split("[telegram] reply:", 1)[1]
    assert "`" not in reply_part and "**" not in reply_part


def test_banner_shows_identity(project: Config) -> None:
    channel, buffer = _channel(project, width=120)
    channel._banner()
    text = buffer.getvalue()
    assert "Test Agent" in text
    assert "mini-agent" in text
    assert str(project.workspace_dir) in text
