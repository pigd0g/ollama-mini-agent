"""Plan tool: a Markdown checklist that the harness keeps in the prompt.

The model passes the whole checklist on every call. The harness stores it with
the session, renders it in the terminal, and re-injects it into the system
prompt before every model call, so the plan survives trimming, compaction and a
restart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .base import Tool, ToolContext, ToolError

DONE = "done"
ACTIVE = "in_progress"
PENDING = "pending"

_MARKS = {"x": DONE, "X": DONE, ">": ACTIVE, "~": ACTIVE}
_LINE = re.compile(r"^\s*[-*]\s+\[(.)\]\s+(.+?)\s*$")


@dataclass
class PlanItem:
    text: str
    status: str = PENDING


@dataclass
class PlanState:
    items: list[PlanItem] = field(default_factory=list)
    note: str = ""

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def done(self) -> int:
        return sum(1 for item in self.items if item.status == DONE)

    @property
    def active(self) -> PlanItem | None:
        return next((item for item in self.items if item.status == ACTIVE), None)

    @property
    def next_pending(self) -> PlanItem | None:
        return next((item for item in self.items if item.status == PENDING), None)

    @property
    def complete(self) -> bool:
        return bool(self.items) and self.done == len(self.items)

    def checklist(self) -> str:
        marks = {DONE: "x", ACTIVE: ">", PENDING: " "}
        return "\n".join(
            f"- [{marks.get(item.status, ' ')}] {item.text}" for item in self.items
        )

    def summary(self) -> str:
        parts = [f"{self.done} of {self.total} steps done"]
        active = self.active
        if active is not None:
            parts.append(f"in progress: {active.text}")
        elif not self.complete:
            pending = self.next_pending
            if pending is not None:
                parts.append(f"next: {pending.text}")
        if self.complete:
            parts.append("all steps complete")
        return " · ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [{"text": item.text, "status": item.status} for item in self.items],
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: object) -> "PlanState | None":
        if not isinstance(data, dict):
            return None
        items: list[PlanItem] = []
        raw_items = data.get("items")
        if isinstance(raw_items, list):
            for raw in raw_items:
                if not isinstance(raw, dict):
                    continue
                text = str(raw.get("text") or "").strip()
                if not text:
                    continue
                status = raw.get("status")
                if status not in {DONE, ACTIVE, PENDING}:
                    status = PENDING
                items.append(PlanItem(text=text, status=str(status)))
        if not items:
            return None
        note = data.get("note")
        return cls(items=items, note=str(note) if isinstance(note, str) else "")


def _normalise(items: list[PlanItem]) -> bool:
    """Allow only one active step; return whether anything was changed."""
    changed = False
    active_seen = False
    for item in items:
        if item.status != ACTIVE:
            continue
        if active_seen:
            item.status = PENDING
            changed = True
        else:
            active_seen = True
    return changed


def parse_checklist(text: str, note: str = "") -> tuple[PlanState, bool]:
    items: list[PlanItem] = []
    for line in text.splitlines():
        match = _LINE.match(line)
        if match is None:
            continue
        content = match.group(2).strip()
        if not content:
            continue
        items.append(PlanItem(text=content, status=_MARKS.get(match.group(1), PENDING)))
    if not items:
        raise ToolError(
            "[invalid checklist] Use lines like '- [ ] step', '- [>] step' "
            "or '- [x] step', and pass the whole checklist."
        )
    normalised = _normalise(items)
    return PlanState(items=items, note=note.strip()), normalised


def render_prompt_block(plan: PlanState | None) -> str:
    if plan is None or not plan.items:
        return ""
    lines = [plan.checklist(), "", plan.summary()]
    if plan.note:
        lines.append(f"note: {plan.note}")
    return "\n".join(lines)


class PlanInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checklist: str = Field(
        min_length=1,
        description=(
            "The whole plan as a Markdown checklist: '- [x] done', '- [>] in progress', "
            "'- [ ] pending'. Replace the entire plan on every call."
        ),
    )
    note: str = Field(
        default="",
        description="Optional: one line on why the plan changed.",
    )


def run_plan(args: PlanInput, ctx: ToolContext) -> str:
    state, normalised = parse_checklist(args.checklist, args.note)
    ctx.plan = state
    if ctx.on_plan_change is not None:
        ctx.on_plan_change(state)
    message = state.summary()
    if normalised:
        message += " Only one step can be in progress; extra active steps were set back to pending."
    return message


TOOLS = [
    Tool(
        name="plan",
        description=(
            "Create or update the step plan for the current task. Pass the whole "
            "checklist every time: '- [x] done', '- [>] in progress', '- [ ] pending'. "
            "Use it for work with three or more steps or several files. Keep exactly one "
            "step in progress and mark a step done only after checking its result."
        ),
        parameters=PlanInput,
        function=run_plan,
    ),
]
