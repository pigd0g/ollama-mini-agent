from __future__ import annotations

from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from mini_agent.channels.terminal import TerminalInput


def test_enter_submits_a_single_line() -> None:
    with create_pipe_input() as pipe:
        session = TerminalInput()._build(input=pipe, output=DummyOutput())
        pipe.send_text("hello\r")
        assert session.prompt("you> ") == "hello"


def test_bracketed_paste_is_one_message() -> None:
    with create_pipe_input() as pipe:
        session = TerminalInput()._build(input=pipe, output=DummyOutput())
        pipe.send_text("\x1b[200~line one\nline two\nline three\x1b[201~\r")
        assert session.prompt("you> ") == "line one\nline two\nline three"


def test_alt_enter_inserts_a_newline() -> None:
    with create_pipe_input() as pipe:
        session = TerminalInput()._build(input=pipe, output=DummyOutput())
        pipe.send_text("one\x1b\rtwo\r")
        assert session.prompt("you> ") == "one\ntwo"


def test_empty_enter_returns_empty_string() -> None:
    with create_pipe_input() as pipe:
        session = TerminalInput()._build(input=pipe, output=DummyOutput())
        pipe.send_text("\r")
        assert session.prompt("you> ") == ""
