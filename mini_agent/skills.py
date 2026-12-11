"""Discover skills from ``skills/<name>/SKILL.md``.

Skills are read-only for the assistant: they are supplied by the user.

Two frontmatter fields matter for selection:

* ``description`` is the human-facing summary. It is capped so the index stays
  compact, cut on a word boundary and ending with ``" …"``.
* ``when`` is optional and is indexed verbatim, never truncated. It is the
  trigger sentence the model should use to decide relevance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from .journal import Journal

_FRONTMATTER = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", re.S)

# Cap for one rendered index line (name, separator and description together).
DESCRIPTION_LINE_LIMIT = 1200
_ELLIPSIS = " …"


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    path: Path
    when: str = ""


def _parse_frontmatter(text: str) -> dict[str, object]:
    match = _FRONTMATTER.match(text)
    if not match:
        return {}
    try:
        parsed = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _first_paragraph(text: str) -> str:
    in_frontmatter = text.startswith("---")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if in_frontmatter:
            if stripped == "---":
                in_frontmatter = False
            continue
        if stripped.startswith(("#", "---", "name:", "description:")):
            continue
        return stripped
    return ""


def _truncate_words(text: str, max_chars: int) -> str:
    """Cut to at most max_chars, at a word boundary, ending with an ellipsis."""
    available = max(max_chars - len(_ELLIPSIS), 1)
    cut = text[:available]
    if len(text) > available and not cut.endswith(" ") and not text[available].isspace():
        space = cut.rfind(" ")
        if space > 0:
            cut = cut[:space]
    cut = cut.rstrip()
    if not cut:
        # A single unbroken token longer than the cap; there is no boundary.
        cut = text[:available]
    return cut + _ELLIPSIS


def _fit_description(
    name: str,
    description: str,
    *,
    has_when: bool,
    journal: "Journal | None",
) -> str:
    # Descriptions with a ``when`` line are indented under it; otherwise the
    # bullet starts with the name. Either way the rendered line stays under the
    # limit.
    prefix_length = 2 if has_when else len(f"- {name} — ")
    budget = max(DESCRIPTION_LINE_LIMIT - prefix_length, 80)
    if len(description) <= budget:
        return description

    capped = _truncate_words(description, budget)
    if journal is not None:
        journal.record(
            "skill_description_truncated",
            skill=name,
            original_chars=len(description),
            kept_chars=len(capped),
            limit=DESCRIPTION_LINE_LIMIT,
        )
    return capped


def discover(skills_dir: Path, journal: "Journal | None" = None) -> list[Skill]:
    if not skills_dir.is_dir():
        return []
    skills: list[Skill] = []
    for folder in sorted(skills_dir.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        document = folder / "SKILL.md"
        if not document.is_file():
            continue
        try:
            text = document.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        meta = _parse_frontmatter(text)
        name = str(meta.get("name") or folder.name).strip() or folder.name

        raw_when = meta.get("when")
        when = raw_when.strip() if isinstance(raw_when, str) else ""

        description = meta.get("description")
        if not isinstance(description, str) or not description.strip():
            description = _first_paragraph(text)
        description = " ".join(str(description).split())
        description = _fit_description(
            name, description, has_when=bool(when), journal=journal
        )

        skills.append(Skill(name=name, description=description, path=document, when=when))
    return skills


def index_block(skills: list[Skill]) -> str:
    if not skills:
        return "No skills are installed."

    lines: list[str] = []
    for skill in skills:
        if skill.when:
            lines.append(f"- {skill.name} — when: {skill.when}")
            if skill.description:
                lines.append(f"  {skill.description}")
        else:
            line = f"- {skill.name}"
            if skill.description:
                line += f" — {skill.description}"
            lines.append(line)

    lines.append("")
    lines.append("Read a skill's SKILL.md before using it:")
    lines.extend(f"- {skill.name}: {skill.path}" for skill in skills)
    return "\n".join(lines)
