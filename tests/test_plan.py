from __future__ import annotations

import threading
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from mini_agent.agent import Agent
from mini_agent.channels.base import Reply
from mini_agent.channels.telegram import TelegramChannel
from mini_agent.channels.terminal import TerminalChannel
from mini_agent.config import Config
from mini_agent.context import ContextBuilder
from mini_agent.journal import Journal
from mini_agent.llm import ChatResult
from mini_agent.render import build_console
from mini_agent.session import Session
from mini_agent.skills import discover
from mini_agent.tools import ToolContext, ToolError, ToolRunner
from mini_agent.tools.plan import PlanState, parse_checklist, render_prompt_block


class Recorder(Reply):
    def __init__(self) -> None:
        self.text = ""
        self.finished = ""
        self.notes: list[str] = []
        self.plans: list[tuple[str, str]] = []

    def delta(self, text: str) -> None:
        self.text += text

    def note(self, text: str) -> None:
        self.notes.append(text)

    def plan(self, checklist: str, summary: str) -> None:
        self.plans.append((checklist, summary))

    def finish(self, text: str) -> None:
        self.finished = text

    def fail(self, text: str) -> None:
        self.notes.append("error: " + text)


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


def _agent(project: Config, journal: Journal, llm) -> Agent:
    runner = ToolRunner(project, ToolContext(cfg=project), journal)
    session = Session(path=project.session_path, journal=journal)
    return Agent(project, llm, session, ContextBuilder(project), runner, journal)


def test_parse_checklist() -> None:
    state, normalised = parse_checklist(
        "- [x] one\n- [>] two\n- [ ] three\n- [ ] four", note="because"
    )

    assert [item.status for item in state.items] == [
        "done",
        "in_progress",
        "pending",
        "pending",
    ]
    assert not normalised
    assert state.summary() == "1 of 4 steps done · in progress: two"
    assert state.checklist() == "- [x] one\n- [>] two\n- [ ] three\n- [ ] four"
    assert state.note == "because"
    assert not state.complete


def test_multiple_active_steps_are_normalised() -> None:
    state, normalised = parse_checklist("- [>] one\n- [~] two\n- [x] three")

    assert normalised
    assert [item.status for item in state.items] == ["in_progress", "pending", "done"]
    assert state.active is not None and state.active.text == "one"


def test_invalid_checklist_is_rejected() -> None:
    with pytest.raises(ToolError):
        parse_checklist("just some prose, no checklist")


def test_plan_tool_updates_context(project, journal) -> None:
    changes: list[PlanState] = []
    ctx = ToolContext(cfg=project, on_plan_change=changes.append)
    runner = ToolRunner(project, ctx, journal)

    outcome = runner.run("plan", {"checklist": "- [ ] a\n- [ ] b"})
    assert outcome.ok
    assert "0 of 2 steps done" in outcome.text
    assert isinstance(ctx.plan, PlanState) and len(changes) == 1

    invalid = runner.run("plan", {"checklist": "nonsense"})
    assert not invalid.ok
    assert ctx.plan.total == 2, "an invalid update leaves the plan alone"


def test_session_persists_plan(project, journal) -> None:
    session = Session(path=project.session_path, journal=journal)
    session.append({"role": "user", "content": "hi"})
    state, _ = parse_checklist("- [>] one\n- [ ] two")
    session.set_plan(state.to_dict())
    session.flush()

    loaded = Session.load(project.session_path, journal)
    assert loaded.plan is not None
    assert loaded.plan["items"][0]["status"] == "in_progress"

    loaded.clear()
    assert loaded.plan is None


def test_context_injects_plan(project) -> None:
    state, _ = parse_checklist("- [x] one\n- [>] two")
    prompt = ContextBuilder(project).build(
        [], "terminal", plan_block=render_prompt_block(state)
    )
    assert "# Current plan" in prompt
    assert "- [x] one" in prompt
    assert "in progress: two" in prompt


def test_agent_plan_round_trip(project, journal) -> None:
    llm = ScriptedLLM(
        [
            ChatResult(
                tool_calls=[
                    {
                        "function": {
                            "name": "plan",
                            "arguments": {
                                "checklist": "- [x] explore\n- [>] implement\n- [ ] verify"
                            },
                        }
                    }
                ]
            ),
            ChatResult(content="Implementing."),
        ]
    )
    agent = _agent(project, journal, llm)
    recorder = Recorder()

    agent.submit("do it", [], "terminal", recorder)

    assert recorder.plans == [
        (
            "- [x] explore\n- [>] implement\n- [ ] verify",
            "1 of 3 steps done · in progress: implement",
        )
    ]
    system = llm.calls[1]["messages"][0]["content"]
    assert "- [x] explore" in system and "- [>] implement" in system
    assert agent.session.plan is not None
    assert agent.session.plan["items"][1]["status"] == "in_progress"
    assert agent.plan_text().startswith("- [x] explore")

    agent.clear_plan()
    assert agent.session.plan is None
    assert agent.plan_text() == "No plan."


def test_plan_auto_clears_when_complete(project, journal) -> None:
    llm = ScriptedLLM(
        [
            ChatResult(
                tool_calls=[
                    {
                        "function": {
                            "name": "plan",
                            "arguments": {"checklist": "- [x] one\n- [x] two"},
                        }
                    }
                ]
            ),
            ChatResult(content="Done."),
        ]
    )
    agent = _agent(project, journal, llm)
    recorder = Recorder()

    agent.submit("go", [], "terminal", recorder)

    assert agent.runner.ctx.plan is None
    assert agent.session.plan is None
    assert any("plan complete: 2 step(s)" in note for note in recorder.notes)


def test_restored_plan_is_loaded(project, journal) -> None:
    session = Session(path=project.session_path, journal=journal)
    state, _ = parse_checklist("- [>] one\n- [ ] two")
    session.set_plan(state.to_dict())
    session.flush()

    loaded = Session.load(project.session_path, journal)
    agent = Agent(
        project,
        ScriptedLLM([]),
        loaded,
        ContextBuilder(project),
        ToolRunner(project, ToolContext(cfg=project), journal),
        journal,
    )

    assert agent.runner.ctx.plan is not None
    assert agent.runner.ctx.plan.items[0].text == "one"


class PlanAgent:
    def __init__(self) -> None:
        self.cancel = threading.Event()
        self.cleared = False
        self.session = SimpleNamespace(count=lambda: 0)

    def plan_text(self) -> str:
        return "- [x] one\n- [ ] two\n\n1 of 2 steps done · next: two"

    def clear_plan(self) -> None:
        self.cleared = True

    def status_text(self) -> str:
        return "status"

    def new_session(self) -> None:
        pass

    def submit(self, *args, **kwargs) -> None:
        pass


def test_terminal_plan_command(project) -> None:
    buffer = StringIO()
    console = build_console(file=buffer, width=70, force_terminal=False)
    agent = PlanAgent()
    channel = TerminalChannel(project, agent, None, console=console)

    assert channel._command("/plan") is True
    assert channel._command("/plan clear") is True

    text = buffer.getvalue()
    assert "- [x] one" in text
    assert "1 of 2 steps done" in text
    assert agent.cleared is True


def test_telegram_plan_command(project, journal) -> None:
    agent = PlanAgent()
    channel = TelegramChannel(project, agent, journal)
    sent: list[str] = []
    channel.send_message = lambda chat_id, text: sent.append(text) or 1

    channel._handle_command(1, "/plan", "")
    channel._handle_command(1, "/plan", "clear")

    assert any("- [x] one" in text for text in sent)
    assert agent.cleared is True
    assert "Plan cleared." in sent


def test_planning_skill_is_discovered() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = Config(
        project_dir=root,
        workspace_dir=root / "workspace",
        runtime_dir=root / ".runtime",
        model="test-model",
    )

    skills = discover(cfg.skills_dir)
    planning = next((skill for skill in skills if skill.name == "planning"), None)
    assert planning is not None
    assert "three or more steps" in planning.when

    prompt = ContextBuilder(cfg).build(skills, "terminal")
    assert "- planning — when:" in prompt
    assert "three or more steps" in prompt
