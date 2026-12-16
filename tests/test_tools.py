from __future__ import annotations

import json
import os
import sys

from mini_agent.config import Config
from mini_agent.tools import ToolRunner, build_tools, search


def test_every_schema_in_flat(runner: ToolRunner) -> None:
    for tool in build_tools():
        schema = tool.schema()
        text = json.dumps(schema)
        for forbidden in ("anyOf", "oneOf", "allOf", "$ref", "$defs", "minimum"):
            assert forbidden not in text, (tool.name, forbidden)
        for prop in schema["function"]["parameters"].get("properties", {}).values():
            assert prop.get("type") in {"string", "integer", "boolean", "array", "object"}


def test_write_read_edit(runner: ToolRunner, project: Config) -> None:
    written = runner.run("write_file", {"file_path": "notes/a.txt", "content": "hello\nworld\n"})
    assert written.ok and "Created" in written.text

    read = runner.run("read_file", {"file_path": "notes/a.txt"})
    assert read.ok
    assert "1\thello" in read.text
    assert "2\tworld" in read.text

    edited = runner.run(
        "edit_file",
        {"file_path": "notes/a.txt", "old_string": "world", "new_string": "there"},
    )
    assert edited.ok
    assert (project.workspace_dir / "notes/a.txt").read_text(encoding="utf-8") == "hello\nthere\n"


def test_edit_requires_read(runner: ToolRunner, project: Config) -> None:
    target = project.workspace_dir / "existing.txt"
    target.write_text("alpha beta alpha\n", encoding="utf-8")
    result = runner.run(
        "edit_file", {"file_path": "existing.txt", "old_string": "alpha", "new_string": "gamma"}
    )
    assert not result.ok
    assert "[read first]" in result.text


def test_edit_ambiguous_and_replace_all(runner: ToolRunner) -> None:
    runner.run("write_file", {"file_path": "dup.txt", "content": "alpha beta alpha\n"})
    runner.run("read_file", {"file_path": "dup.txt"})

    ambiguous = runner.run(
        "edit_file", {"file_path": "dup.txt", "old_string": "alpha", "new_string": "gamma"}
    )
    assert not ambiguous.ok and "[ambiguous]" in ambiguous.text

    replaced = runner.run(
        "edit_file",
        {
            "file_path": "dup.txt",
            "old_string": "alpha",
            "new_string": "gamma",
            "replace_all": True,
        },
    )
    assert replaced.ok


def test_edit_creates_missing_file(runner: ToolRunner, project: Config) -> None:
    result = runner.run(
        "edit_file", {"file_path": "new/file.md", "old_string": "", "new_string": "# Title\n"}
    )
    assert result.ok and "Created" in result.text
    assert (project.workspace_dir / "new/file.md").read_text(encoding="utf-8") == "# Title\n"


def test_write_blocked_inside_project(runner: ToolRunner, project: Config) -> None:
    result = runner.run(
        "write_file",
        {"file_path": str(project.project_dir / "IDENTITY.md"), "content": "nope"},
    )
    assert not result.ok
    assert "[blocked]" in result.text
    assert "Test Agent" in (project.project_dir / "IDENTITY.md").read_text(encoding="utf-8")

    read = runner.run("read_file", {"file_path": str(project.project_dir / "IDENTITY.md")})
    assert read.ok
    edit = runner.run(
        "edit_file",
        {
            "file_path": str(project.project_dir / "IDENTITY.md"),
            "old_string": "Test Agent",
            "new_string": "Nope",
        },
    )
    assert not edit.ok
    assert "[blocked]" in edit.text
    assert "Test Agent" in (project.project_dir / "IDENTITY.md").read_text(encoding="utf-8")


def test_project_writes_allowed_when_restriction_disabled(
    runner: ToolRunner, project: Config
) -> None:
    project.restrict_project_writes = False
    target = project.project_dir / "notes.txt"
    result = runner.run("write_file", {"file_path": str(target), "content": "allowed\n"})
    assert result.ok
    assert target.read_text(encoding="utf-8") == "allowed\n"

    read = runner.run("read_file", {"file_path": str(project.project_dir / "IDENTITY.md")})
    assert read.ok
    edit = runner.run(
        "edit_file",
        {
            "file_path": str(project.project_dir / "IDENTITY.md"),
            "old_string": "Test Agent",
            "new_string": "Edited Agent",
        },
    )
    assert edit.ok
    assert "Edited Agent" in (project.project_dir / "IDENTITY.md").read_text(encoding="utf-8")


def test_write_allowed_outside_project(runner: ToolRunner, project: Config, tmp_path) -> None:
    outside = tmp_path / "elsewhere" / "note.txt"
    result = runner.run("write_file", {"file_path": str(outside), "content": "outside\n"})
    assert result.ok
    assert outside.read_text(encoding="utf-8") == "outside\n"


def test_read_offset_and_limit(runner: ToolRunner) -> None:
    runner.run("write_file", {"file_path": "lines.txt", "content": "a\nb\nc\nd\n"})
    result = runner.run("read_file", {"file_path": "lines.txt", "offset": 2, "limit": 2})
    assert result.ok
    assert "2\tb" in result.text and "3\tc" in result.text
    assert "continue with offset=4" in result.text


def test_list_directory(runner: ToolRunner) -> None:
    runner.run("write_file", {"file_path": "src/app.py", "content": "print('x')\n"})
    runner.run("write_file", {"file_path": "node_modules/pkg/index.js", "content": "x\n"})
    result = runner.run("list_directory", {"path": "", "depth": 2})
    assert result.ok
    assert "src/" in result.text and "app.py" in result.text
    assert "node_modules" not in result.text


def test_unknown_tool_and_bad_arguments(runner: ToolRunner) -> None:
    unknown = runner.run("nope", {})
    assert not unknown.ok and "[unknown tool]" in unknown.text

    invalid = runner.run("read_file", {"file_path": "x", "surprise": 1})
    assert not invalid.ok and "[invalid arguments]" in invalid.text


def test_bash_stdout_cwd_and_exit_code(runner: ToolRunner, project: Config) -> None:
    out = runner.run("bash", {"command": "python -c \"print('hi')\""})
    assert out.ok and "hi" in out.text

    cwd = runner.run("bash", {"command": "python -c \"import os; print(os.getcwd())\""})
    assert cwd.ok
    assert str(project.workspace_dir) in cwd.text, cwd.text

    failed = runner.run("bash", {"command": "python -c \"raise SystemExit(3)\""})
    assert failed.ok  # the tool ran; the exit code is in the output
    assert "[exit code 3]" in failed.text


def test_bash_timeout(runner: ToolRunner) -> None:
    command = "Start-Sleep -Seconds 10" if os.name == "nt" else "sleep 10"
    result = runner.run("bash", {"command": command, "timeout": 1})
    assert "[timeout]" in result.text


def test_grep_python_fallback(monkeypatch, runner: ToolRunner, project: Config) -> None:
    runner.run("write_file", {"file_path": "one.py", "content": "API_KEY = 'x'\nother = 1\n"})
    runner.run("write_file", {"file_path": "two.md", "content": "API_KEY here\n"})
    monkeypatch.setattr(search.shutil, "which", lambda name: None)

    hits = runner.run("grep", {"pattern": "API_KEY", "path": ""})
    assert hits.ok
    assert "one.py:1:" in hits.text
    assert "two.md:1:" in hits.text

    filtered = runner.run("grep", {"pattern": "API_KEY", "glob": "*.py"})
    assert "two.md" not in filtered.text

    missing = runner.run("grep", {"pattern": "nothing-here"})
    assert missing.text == "No matches."

    bad = runner.run("grep", {"pattern": "(["})
    assert not bad.ok and "[invalid regex]" in bad.text


def test_bash_env_scrubbed(runner: ToolRunner, project: Config, monkeypatch) -> None:
    monkeypatch.setenv("SOME_API_KEY", "secret-value")
    result = runner.run(
        "bash", {"command": "python -c \"import os; print(os.environ.get('SOME_API_KEY'))\""}
    )
    assert result.ok
    assert "secret-value" not in result.text


def test_tool_output_is_clipped(monkeypatch, runner: ToolRunner, project: Config) -> None:
    project.tool_output_limit = 200
    result = runner.run(
        "bash", {"command": "python -c \"print('x' * 5000)\""}
    )
    assert len(result.text) < 1000
    assert "clipped" in result.text
