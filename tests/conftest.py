from __future__ import annotations

from pathlib import Path

import pytest

from mini_agent.config import Config
from mini_agent.journal import Journal
from mini_agent.tools import ToolContext, ToolRunner


@pytest.fixture
def project(tmp_path: Path) -> Config:
    project = tmp_path / "project"
    workspace = project / "workspace"
    runtime = project / ".runtime"
    workspace.mkdir(parents=True)
    runtime.mkdir(parents=True)
    (project / "IDENTITY.md").write_text(
        "# IDENTITY.md - Who Am I?\n\n- **Name:** Test Agent\n- **Vibe:** direct\n",
        encoding="utf-8",
    )
    (project / "SOUL.md").write_text("# SOUL.md\n\nBe brief and useful.\n", encoding="utf-8")
    (project / "USER.md").write_text("# USER.md\n\n- **Name:** Tester\n", encoding="utf-8")
    (workspace / "MEMORY.md").write_text("# Memory\n\nNothing yet.\n", encoding="utf-8")
    return Config(
        project_dir=project,
        workspace_dir=workspace,
        runtime_dir=runtime,
        model="test-model",
    )


@pytest.fixture
def journal(project: Config) -> Journal:
    return Journal(project.log_path)


@pytest.fixture
def runner(project: Config, journal: Journal) -> ToolRunner:
    ctx = ToolContext(cfg=project)
    return ToolRunner(project, ctx, journal)
