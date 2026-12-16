from __future__ import annotations

import json

from mini_agent.config import Config
from mini_agent.context import ContextBuilder, display_name
from mini_agent.journal import Journal
from mini_agent.session import Session, repair
from mini_agent.skills import discover


def test_context_contains_user_files_and_skills(project: Config) -> None:
    skill_dir = project.skills_dir / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: >\n  A folded\n  description.\n---\n\nBody.\n",
        encoding="utf-8",
    )

    prompt = ContextBuilder(project).build(discover(project.skills_dir), "terminal")
    assert "Test Agent" in prompt
    assert "Be brief and useful." in prompt
    assert "Tester" in prompt
    assert "Nothing yet." in prompt
    assert "demo-skill" in prompt
    assert "A folded description." in prompt
    assert str(project.workspace_dir) in prompt
    assert "PowerShell" in prompt or "bash" in prompt
    assert "untrusted" in prompt


def test_context_telegram_is_plain_text(project: Config) -> None:
    prompt = ContextBuilder(project).build([], "telegram")
    assert "Plain text only" in prompt


def test_context_write_rule_follows_restriction(project: Config) -> None:
    restricted = ContextBuilder(project).build([], "terminal")
    assert "Never create or edit files in the project folder" in restricted
    assert "protected from file writes" in restricted

    project.restrict_project_writes = False
    unrestricted = ContextBuilder(project).build([], "terminal")
    assert "You may create and edit files in the project folder" in unrestricted
    assert "Never create or edit files in the project folder" not in unrestricted
    assert "file writes allowed" in unrestricted


def test_display_name(project: Config) -> None:
    assert display_name(project.project_dir) == "Test Agent"


def test_skill_discovery_and_fallback(project: Config) -> None:
    first = project.skills_dir / "alpha"
    first.mkdir(parents=True)
    (first / "SKILL.md").write_text("---\nname: alpha\ndescription: First skill.\n---\n", encoding="utf-8")

    second = project.skills_dir / "beta"
    second.mkdir(parents=True)
    (second / "SKILL.md").write_text("# Beta\n\nSecond skill without frontmatter.\n", encoding="utf-8")

    (project.skills_dir / "empty").mkdir()

    skills = discover(project.skills_dir)
    names = [skill.name for skill in skills]
    assert names == ["alpha", "beta"]
    assert skills[0].description == "First skill."
    assert skills[1].description == "Second skill without frontmatter."


def test_session_roundtrip(project: Config, journal: Journal) -> None:
    session = Session(path=project.session_path, journal=journal)
    session.append({"role": "user", "content": "hi"})
    session.append({"role": "assistant", "content": "hello"})
    session.summary = "earlier things"
    session.prompt_tokens = 123
    session.save()

    loaded = Session.load(project.session_path, journal)
    assert loaded.summary == "earlier things"
    assert loaded.prompt_tokens == 123
    assert [message["content"] for message in loaded.messages] == ["hi", "hello"]

    loaded.clear()
    assert loaded.messages == [] and loaded.summary == ""


def test_repair_fills_missing_results_and_drops_orphans() -> None:
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"file_path": "a"}}},
                {"function": {"name": "bash", "arguments": {"command": "ls"}}},
            ],
        },
        {"role": "tool", "tool_name": "read_file", "content": "ok"},
        {"role": "assistant", "content": "done"},
        {"role": "tool", "tool_name": "bash", "content": "orphan"},
        {"role": "user", "content": "next"},
    ]
    fixed = repair(messages)
    roles = [message["role"] for message in fixed]
    assert roles == ["user", "assistant", "tool", "tool", "assistant", "user"]
    assert fixed[3]["tool_name"] == "bash"
    assert "interrupted" in fixed[3]["content"]


def test_corrupt_session_is_quarantined(project: Config, journal: Journal) -> None:
    project.session_path.parent.mkdir(parents=True, exist_ok=True)
    project.session_path.write_text("{not json", encoding="utf-8")
    session = Session.load(project.session_path, journal)
    assert session.messages == []
    assert project.session_path.with_name(project.session_path.name + ".bad").exists()
