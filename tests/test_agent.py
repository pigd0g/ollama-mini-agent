from __future__ import annotations

from pathlib import Path

from mini_agent.agent import Agent
from mini_agent.channels.base import Reply
from mini_agent.config import Config
from mini_agent.context import ContextBuilder
from mini_agent.journal import Journal
from mini_agent.llm import ChatResult, LLMCancelled
from mini_agent.session import Session
from mini_agent.tools import ToolContext, ToolRunner


class Recorder(Reply):
    def __init__(self) -> None:
        self.text = ""
        self.finished = ""
        self.notes: list[str] = []
        self.errors: list[str] = []
        self.tool_starts: list[tuple[str, str]] = []

    def delta(self, text: str) -> None:
        self.text += text

    def note(self, text: str) -> None:
        self.notes.append(text)

    def tool_started(self, name: str, detail: str) -> None:
        self.tool_starts.append((name, detail))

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


def _agent(project: Config, journal: Journal, llm: ScriptedLLM) -> Agent:
    runner = ToolRunner(project, ToolContext(cfg=project), journal)
    session = Session(path=project.session_path, journal=journal)
    return Agent(project, llm, session, ContextBuilder(project), runner, journal)


def test_simple_turn_persists(project: Config, journal: Journal) -> None:
    llm = ScriptedLLM([ChatResult(content="Hello!", prompt_tokens=7)])
    agent = _agent(project, journal, llm)
    recorder = Recorder()

    agent.submit("hi", [], "terminal", recorder)

    assert recorder.text == "Hello!"
    assert recorder.finished == "Hello!"
    assert [message["role"] for message in agent.session.messages] == ["user", "assistant"]
    assert agent.session.prompt_tokens == 7

    reloaded = Session.load(project.session_path, journal)
    assert [message["role"] for message in reloaded.messages] == ["user", "assistant"]


def test_tool_round(project: Config, journal: Journal) -> None:
    (project.workspace_dir / "x.txt").write_text("hello file\n", encoding="utf-8")
    llm = ScriptedLLM(
        [
            ChatResult(
                thinking="need the file",
                tool_calls=[
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"file_path": "x.txt"},
                        }
                    }
                ],
                prompt_tokens=11,
            ),
            ChatResult(content="Done", prompt_tokens=42),
        ]
    )
    agent = _agent(project, journal, llm)
    recorder = Recorder()

    agent.submit("read x", [], "terminal", recorder)

    roles = [message["role"] for message in agent.session.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert agent.session.messages[1]["thinking"] == "need the file"
    assert "hello file" in agent.session.messages[2]["content"]
    assert recorder.finished == "Done"
    assert recorder.tool_starts == [("read_file", "x.txt")]
    assert any("read_file" in note for note in recorder.notes)
    assert agent.session.prompt_tokens == 42
    assert llm.calls[0]["tools"] is not None and llm.calls[1]["tools"] is not None


def test_round_limit_forces_final_answer(project: Config, journal: Journal) -> None:
    project.max_rounds = 1
    (project.workspace_dir / "x.txt").write_text("data\n", encoding="utf-8")
    llm = ScriptedLLM(
        [
            ChatResult(
                tool_calls=[
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"file_path": "x.txt"},
                        }
                    }
                ]
            ),
            ChatResult(content="final"),
        ]
    )
    agent = _agent(project, journal, llm)
    recorder = Recorder()

    agent.submit("go", [], "terminal", recorder)

    assert len(llm.calls) == 2
    assert llm.calls[0]["tools"] is not None
    assert llm.calls[1]["tools"] is None
    assert "tool-call limit" in llm.calls[1]["messages"][-1]["content"]
    assert recorder.finished == "final"
    assert agent.session.messages[-1]["content"] == "final"


def test_cancellation_preserves_partial_reply(project: Config, journal: Journal) -> None:
    llm = ScriptedLLM([LLMCancelled("partial answer")])
    agent = _agent(project, journal, llm)
    recorder = Recorder()

    agent.submit("hi", [], "terminal", recorder)

    assert "cancelled" in recorder.notes
    last = agent.session.messages[-1]
    assert last["role"] == "assistant"
    assert "partial answer" in last["content"]
    assert "[Cancelled by the user.]" in last["content"]


def test_unknown_tool_returns_error_to_model(project: Config, journal: Journal) -> None:
    llm = ScriptedLLM(
        [
            ChatResult(tool_calls=[{"function": {"name": "nope", "arguments": {}}}]),
            ChatResult(content="ok"),
        ]
    )
    agent = _agent(project, journal, llm)
    agent.submit("go", [], "terminal", Recorder())

    tool_message = agent.session.messages[2]
    assert tool_message["role"] == "tool"
    assert "[unknown tool]" in tool_message["content"]


def test_image_budget(project: Config, journal: Journal) -> None:
    project.image_context_count = 1
    project.inbox_dir.mkdir(parents=True, exist_ok=True)
    for name in ("a.jpg", "b.jpg"):
        (project.inbox_dir / name).write_bytes(b"fake-image-" + name.encode())
    agent = _agent(project, journal, ScriptedLLM([]))
    agent.session.messages = [
        {"role": "user", "content": "first", "images": ["inbox/a.jpg"]},
        {"role": "assistant", "content": "one"},
        {"role": "user", "content": "second", "images": ["inbox/b.jpg"]},
    ]

    messages = agent._request_messages("terminal", [], None)
    with_images = [message for message in messages if message.get("images")]
    assert len(with_images) == 1
    assert with_images[0]["content"] == "second"
