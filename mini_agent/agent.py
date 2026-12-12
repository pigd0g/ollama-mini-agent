"""The turn loop: model calls, tool execution, cancellation, persistence."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from .channels.base import FanoutReply, Reply
from .budget import estimate_tokens, trim_tool_results
from .compact import compact
from .config import Config
from .context import ContextBuilder
from .journal import Journal
from .llm import ChatResult, LLM, LLMCancelled, is_context_overflow
from .session import Session, repair
from .skills import Skill, discover
from .tools.base import ToolRunner
from .tools.plan import PlanState, render_prompt_block

_FINAL_NUDGE = (
    "You have reached the tool-call limit for this message. "
    "Give your best final answer now, without calling tools."
)


def _call_detail(name: str, args: Any) -> str:
    value: object = ""
    if isinstance(args, dict):
        for key in ("command", "file_path", "path", "query", "url", "pattern"):
            if key in args:
                value = args[key]
                break
    text = " ".join(str(value or "").split())
    if len(text) > 120:
        text = text[:120] + "…"
    return text


def _summarise_call(name: str, args: Any) -> str:
    detail = _call_detail(name, args)
    return f"{name}: {detail}" if detail else name


class Agent:
    def __init__(
        self,
        cfg: Config,
        llm: LLM,
        session: Session,
        context: ContextBuilder,
        runner: ToolRunner,
        journal: Journal,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.session = session
        self.context = context
        self.runner = runner
        self.journal = journal
        self.cancel = threading.Event()
        self.lock = threading.Lock()
        self.busy = False
        self.busy_origin = ""
        self.mirror: Reply | None = None
        self.started_at = time.monotonic()
        self._last_call: tuple[str, str] | None = None
        self._image_cache: dict[str, bytes] = {}

        restored = PlanState.from_dict(session.plan) if session.plan else None
        if restored is not None and restored.complete:
            restored = None
            session.set_plan(None)
        runner.ctx.plan = restored
        runner.ctx.on_plan_change = self._store_plan

    # -- state -------------------------------------------------------
    def new_session(self) -> None:
        self.cancel.set()
        while True:
            try:
                if self.lock.acquire(timeout=0.25):
                    break
            except KeyboardInterrupt:
                self.cancel.set()
        try:
            self.session.clear()
            self.runner.reset()
            self.runner.ctx.plan = None
            self._image_cache.clear()
            self._last_call = None
            self.cancel.clear()
        finally:
            self.lock.release()

    def shutdown(self) -> None:
        self.cancel.set()
        self.session.flush()
        try:
            self.llm.close()
        except Exception:
            pass

    def status_text(self) -> str:
        session = self.session
        summary = f"{len(session.summary)} chars" if session.summary else "none"
        uptime = int(time.monotonic() - self.started_at)
        telegram = "on" if self.cfg.telegram_enabled else "off"
        plan = self.runner.ctx.plan
        plan_line = f"{plan.done}/{plan.total} steps done" if plan is not None else "none"
        return "\n".join(
            [
                f"model: {self.cfg.model}",
                f"workspace: {self.cfg.workspace_dir}",
                f"session: {session.count()} messages · last prompt {session.prompt_tokens} tokens · summary {summary}",
                f"skills: {len(discover(self.cfg.skills_dir, self.journal))} · tools: {len(self.runner.tools)}",
                f"plan: {plan_line}",
                f"telegram: {telegram} · uptime: {uptime // 3600}h {(uptime % 3600) // 60}m",
                f"compaction at {self.cfg.compact_at_tokens} prompt tokens",
            ]
        )

    # -- plan ---------------------------------------------------------
    def _store_plan(self, plan: PlanState | None) -> None:
        self.session.set_plan(plan.to_dict() if plan is not None else None)
        if plan is not None:
            self.journal.record("plan_updated", done=plan.done, total=plan.total)

    def _complete_plan(self, reply: Reply) -> None:
        plan = self.runner.ctx.plan
        if plan is None or not plan.complete:
            return
        reply.note(f"plan complete: {plan.total} step(s)")
        self.journal.record("plan_completed", steps=plan.total)
        self.runner.ctx.plan = None
        self.session.set_plan(None)

    def plan_text(self) -> str:
        plan = self.runner.ctx.plan
        if plan is None or not plan.items:
            return "No plan."
        lines = [plan.checklist(), "", plan.summary()]
        if plan.note:
            lines.append(f"note: {plan.note}")
        return "\n".join(lines)

    def clear_plan(self) -> None:
        if self.runner.ctx.plan is None:
            return
        self.runner.ctx.plan = None
        self.session.set_plan(None)
        self.journal.record("plan_cleared")

    # -- entry point -------------------------------------------------
    def submit(self, text: str, images: list[str], origin: str, reply: Reply) -> None:
        if self.mirror is not None and origin != "terminal":
            self.mirror.incoming(origin, text, len(images))
            reply = FanoutReply(reply, self.mirror)

        if self.lock.locked():
            reply.note("waiting for the running turn to finish (Ctrl+C or /stop cancels it)")
        while True:
            try:
                if self.lock.acquire(timeout=0.25):
                    break
            except KeyboardInterrupt:
                self.cancel.set()
                reply.note("cancelling the running turn; your message will run next")

        try:
            self.busy = True
            self.busy_origin = origin
            self.cancel.clear()
            self._last_call = None
            try:
                self._run_turn(text, images, origin, reply)
            except LLMCancelled as stop:
                partial = stop.content.strip()
                note = "[Cancelled by the user.]"
                content = f"{partial}\n\n{note}" if partial else note
                self.session.append({"role": "assistant", "content": content})
                reply.cancelled()
            except KeyboardInterrupt:
                self.cancel.set()
                self.session.append(
                    {"role": "assistant", "content": "[Cancelled by the user.]"}
                )
                reply.cancelled()
            except Exception as error:
                self.journal.record(
                    "turn_failed", origin=origin, error=f"{type(error).__name__}: {error}"
                )
                self.session.messages = repair(self.session.messages)
                reply.fail(f"{type(error).__name__}: {error}")
            finally:
                self.busy = False
                self.busy_origin = ""
                self.cancel.clear()
                self.session.flush()
        finally:
            self.lock.release()

    # -- turn --------------------------------------------------------
    def _run_turn(self, text: str, images: list[str], origin: str, reply: Reply) -> None:
        user: dict[str, Any] = {"role": "user", "content": text}
        if images:
            user["images"] = list(images)
        self.session.append(user)

        if self.session.prompt_tokens >= self.cfg.compact_at_tokens or estimate_tokens(
            self.session.messages
        ) >= self.cfg.compact_at_tokens:
            reply.note("summarising older context")
            if compact(self.session, self.cfg, self.llm, self.journal, self.cancel):
                self._image_cache.clear()

        skills = discover(self.cfg.skills_dir, self.journal)
        rounds = max(self.cfg.max_rounds, 1)
        for _ in range(rounds):
            if self.cancel.is_set():
                raise LLMCancelled()
            result = self._ask(origin, skills, reply)
            if result.prompt_tokens:
                self.session.prompt_tokens = result.prompt_tokens
            if result.done_reason == "length":
                reply.note("the reply hit the output limit")
            if result.tool_calls:
                self._handle_tools(result, reply)
                continue
            self.session.append({"role": "assistant", "content": result.content})
            reply.finish(result.content)
            self._complete_plan(reply)
            self.journal.record(
                "turn",
                origin=origin,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                chars=len(result.content),
            )
            return

        reply.note("tool limit reached; asking for a final answer")
        result = self._ask(origin, skills, reply, extra_user=_FINAL_NUDGE, tools=False)
        self.session.append({"role": "assistant", "content": result.content})
        reply.finish(result.content)
        self._complete_plan(reply)
        self.journal.record(
            "turn",
            origin=origin,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            chars=len(result.content),
            limited=True,
        )

    def _ask(
        self,
        origin: str,
        skills: list[Skill],
        reply: Reply,
        *,
        extra_user: str | None = None,
        tools: bool = True,
    ) -> ChatResult:
        messages = self._request_messages(origin, skills, extra_user)
        # Reserve room for the system prompt and the request envelope.
        budget = max(self.cfg.compact_at_tokens - 2_000, 1_000)
        if estimate_tokens(messages) > budget:
            saved = trim_tool_results(self.session.messages, budget, self.journal)
            if saved:
                reply.note(f"trimmed {saved:,} characters of older tool output")
                messages = self._request_messages(origin, skills, extra_user)

        reply.begin_round()
        try:
            return self.llm.chat_stream(
                messages,
                self.runner.schemas() if tools else None,
                reply.delta,
                self.cancel,
                reply.note,
            )
        except Exception as error:
            if not is_context_overflow(error):
                raise
            saved = trim_tool_results(
                self.session.messages, max(int(budget * 0.6), 1_000), self.journal
            )
            if not saved:
                raise
            reply.note("the context was full; trimmed older tool output and retrying")
            messages = self._request_messages(origin, skills, extra_user)
            reply.begin_round()
            return self.llm.chat_stream(
                messages,
                self.runner.schemas() if tools else None,
                reply.delta,
                self.cancel,
                reply.note,
            )

    # -- tools -------------------------------------------------------
    def _handle_tools(self, result: ChatResult, reply: Reply) -> None:
        assistant: dict[str, Any] = {"role": "assistant", "content": result.content}
        if result.thinking:
            assistant["thinking"] = result.thinking
        assistant["tool_calls"] = result.tool_calls
        self.session.append(assistant)
        reply.end_round()

        for index, call in enumerate(result.tool_calls):
            if self.cancel.is_set():
                for remaining in result.tool_calls[index:]:
                    self._append_tool_result(
                        remaining, "[cancelled] The turn stopped before this call ran."
                    )
                raise LLMCancelled()

            function = call.get("function") or {}
            name = str(function.get("name") or "")
            args = function.get("arguments") or {}
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False, default=str))
            if key == self._last_call:
                text = (
                    "[duplicate call] You just ran this exact call. "
                    "Change the arguments or take a different approach."
                )
                ok, elapsed = False, 0.0
            else:
                self._last_call = key
                reply.tool_started(name, _call_detail(name, args))
                outcome = self.runner.run(name, args, cancel=self.cancel)
                text, ok, elapsed = outcome.text, outcome.ok, outcome.elapsed

            self._append_tool_result(call, text)
            plan = self.runner.ctx.plan
            if name == "plan" and ok and plan is not None and plan.items:
                reply.plan(plan.checklist(), plan.summary())
            else:
                reply.note(
                    f"{_summarise_call(name, args)} · {'ok' if ok else 'failed'} · {elapsed:.1f}s"
                )

    def _append_tool_result(self, call: dict[str, Any], content: str) -> None:
        function = call.get("function") or {}
        self.session.append(
            {
                "role": "tool",
                "tool_name": str(function.get("name") or "tool"),
                "content": content,
            }
        )

    # -- request assembly -------------------------------------------
    def _load_image(self, reference: str) -> bytes | None:
        path = Path(reference)
        if not path.is_absolute():
            path = self.cfg.workspace_dir / reference
        key = str(path)
        cached = self._image_cache.get(key)
        if cached is not None:
            return cached
        try:
            data = path.read_bytes()
        except OSError:
            return None
        if len(self._image_cache) > 24:
            self._image_cache.clear()
        self._image_cache[key] = data
        return data

    def _request_messages(
        self, origin: str, skills: list[Skill], extra_user: str | None = None
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": self.context.build(
                    skills, origin, plan_block=render_prompt_block(self.runner.ctx.plan)
                ),
            }
        ]
        if self.session.summary:
            messages.append(
                {
                    "role": "assistant",
                    "content": "[Summary of the conversation before this point]\n\n"
                    + self.session.summary,
                }
            )

        budget = self.cfg.image_context_count
        keep: dict[int, list[str]] = {}
        for index in range(len(self.session.messages) - 1, -1, -1):
            message = self.session.messages[index]
            if message.get("role") != "user" or not message.get("images"):
                continue
            selected = list(message["images"])[:budget]
            if selected:
                keep[index] = selected
                budget -= len(selected)
            if budget <= 0:
                break

        for index, message in enumerate(self.session.messages):
            clean = {key: value for key, value in message.items() if key != "images"}
            references = keep.get(index)
            if references:
                images = [self._load_image(item) for item in references]
                images = [image for image in images if image]
                if images:
                    clean["images"] = images
            messages.append(clean)

        if extra_user:
            messages.append({"role": "user", "content": extra_user})
        return messages
