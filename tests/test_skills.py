from __future__ import annotations

import json
from pathlib import Path

from mini_agent.config import Config
from mini_agent.context import ContextBuilder
from mini_agent.journal import Journal
from mini_agent.skills import DESCRIPTION_LINE_LIMIT, discover, index_block


def _write_skill(
    project: Config, folder: str, frontmatter: str, body: str = "Body."
) -> None:
    path = project.skills_dir / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text(
        f"---\n{frontmatter}\n---\n\n{body}\n", encoding="utf-8"
    )


def test_long_description_is_capped_on_a_word_boundary(
    project: Config, journal: Journal
) -> None:
    words = " ".join(["word"] * 400)  # about 2,000 characters
    _write_skill(project, "big", f"name: big\ndescription: {words}")

    skills = discover(project.skills_dir, journal)
    assert len(skills) == 1
    description = skills[0].description

    assert description.endswith(" …")
    assert description[: -len(" …")].rstrip().endswith("word"), "never cut mid-word"
    line = next(
        line for line in index_block(skills).splitlines() if line.startswith("- big")
    )
    assert len(line) <= DESCRIPTION_LINE_LIMIT

    events = [
        json.loads(line)
        for line in project.log_path.read_text(encoding="utf-8").splitlines()
    ]
    truncated = [item for item in events if item["event"] == "skill_description_truncated"]
    assert len(truncated) == 1
    assert truncated[0]["skill"] == "big"
    assert truncated[0]["original_chars"] == len(words)


def test_discover_without_journal_still_works(project: Config) -> None:
    words = " ".join(["word"] * 400)
    _write_skill(project, "quiet", f"name: quiet\ndescription: {words}")

    skills = discover(project.skills_dir)
    assert skills[0].description.endswith(" …")
    assert not project.log_path.exists()


def test_when_is_verbatim_and_description_follows(project: Config) -> None:
    when = (
        "Use whenever the user wants anything with video or audio, including "
        "convert this video, make it smaller or add my logo."
    )
    words = " ".join(["detail"] * 400)
    _write_skill(
        project,
        "ffmpeg",
        f"name: ffmpeg\ndescription: {words}\nwhen: {when}",
    )

    skills = discover(project.skills_dir)
    assert skills[0].when == when

    lines = index_block(skills).splitlines()
    when_line = f"- ffmpeg — when: {when}"
    assert when_line in lines

    description_line = lines[lines.index(when_line) + 1]
    assert description_line.startswith("  ")
    assert description_line.endswith(" …")
    assert len(description_line) <= DESCRIPTION_LINE_LIMIT
    assert description_line.strip() != "…"


def test_without_when_the_format_is_unchanged(project: Config) -> None:
    _write_skill(project, "alpha", "name: alpha\ndescription: First skill.")

    block = index_block(discover(project.skills_dir))
    assert "- alpha — First skill." in block
    assert "when:" not in block


def test_missing_frontmatter_falls_back_to_first_paragraph(project: Config) -> None:
    folder = project.skills_dir / "beta"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "# Beta\n\nSecond skill without frontmatter.\n", encoding="utf-8"
    )

    skills = discover(project.skills_dir)
    assert skills[0].name == "beta"
    assert skills[0].description == "Second skill without frontmatter."
    assert skills[0].when == ""


def test_short_description_is_not_journaled(project: Config, journal: Journal) -> None:
    _write_skill(project, "short", "name: short\ndescription: Short summary.")
    discover(project.skills_dir, journal)
    assert not project.log_path.exists()


def test_real_ffmpeg_trigger_survives_the_index() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = Config(
        project_dir=root,
        workspace_dir=root / "workspace",
        runtime_dir=root / ".runtime",
        model="test-model",
    )
    skills = discover(cfg.skills_dir)
    block = index_block(skills)
    assert "convert this video" in block

    prompt = ContextBuilder(cfg).build(skills, "terminal")
    assert "convert this video" in prompt
