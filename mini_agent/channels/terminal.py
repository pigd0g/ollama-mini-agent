"""Terminal chat channel."""

from __future__ import annotations

import sys
from typing import Any, Callable

from rich.console import Console
from rich.text import Text

from ..config import Config
from ..context import display_name
from ..render import MarkdownStream, build_console
from .base import Reply


class TerminalInput:
    """Read one submission, keeping bracketed pastes intact.

    Enter submits. Alt+Enter inserts a newline while composing. Pasted text
    arrives through a bracketed-paste event, so its newlines stay inside the
    buffer and the whole paste is submitted as one message.
    """

    def __init__(self) -> None:
        self._session: Any = None
        self._patch_stdout: Any = None

    def _build(self, **overrides: Any) -> Any:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.styles import Style

        bindings = KeyBindings()

        @bindings.add("enter")
        def _submit(event: Any) -> None:
            event.current_buffer.validate_and_handle()

        @bindings.add("escape", "enter")
        def _newline(event: Any) -> None:
            event.current_buffer.insert_text("\n")

        options: dict[str, Any] = {
            "multiline": True,
            "key_bindings": bindings,
            "style": Style.from_dict({"prompt": "bold #c9a0ff"}),
            "prompt_continuation": FormattedText([("class:prompt", "...> ")]),
        }
        options.update(overrides)
        return PromptSession(**options)

    def _ensure(self) -> Any:
        if self._session is None:
            from prompt_toolkit.patch_stdout import patch_stdout

            self._session = self._build()
            self._patch_stdout = patch_stdout
        return self._session

    def read(self, marker: str = "you>") -> str:
        session = self._ensure()
        from prompt_toolkit.formatted_text import FormattedText

        with self._patch_stdout():
            return session.prompt(FormattedText([("class:prompt", marker + " ")]))


class TerminalReply(Reply):
    def __init__(self, console: Console) -> None:
        self.console = console
        self.stream = MarkdownStream(console, live=console.is_terminal)

    def begin_round(self) -> None:
        self.stream.begin()

    def delta(self, text: str) -> None:
        self.stream.delta(text)

    def end_round(self) -> None:
        self.stream.end()

    def note(self, text: str) -> None:
        self.stream.note(f"[{text}]")

    def plan(self, checklist: str, summary: str) -> None:
        self.stream.end()
        self.console.print(Text("plan", style="term.heading"))
        for line in checklist.splitlines():
            if line.startswith("- [x]"):
                style = "term.plan_done"
            elif line.startswith("- [>]"):
                style = "term.plan_active"
            else:
                style = "markdown.body"
            self.console.print(Text("  " + line, style=style))
        self.console.print(Text("  " + summary, style="term.note"))

    def finish(self, text: str) -> None:
        self.stream.finish(text)

    def fail(self, text: str) -> None:
        self.stream.fail(text)


class TerminalMirror(Reply):
    """Shows turns that started on another channel in the terminal.

    Live redraws are disabled here: the terminal prompt is usually waiting for
    input while a Telegram turn runs, and cursor movement would erase it.
    """

    def __init__(self, console: Console, origin: str) -> None:
        self.console = console
        self.origin = origin
        self.stream = MarkdownStream(console, live=False)

    def incoming(self, origin: str, text: str, images: int) -> None:
        label = Text(f"[{self.origin}] ", style="term.dim")
        if images:
            label.append(f"[{images} image(s)] ", style="term.dim")
        self.console.print()
        self.console.print(Text.assemble(label, (text, "markdown.body")))
        self.console.print(Text(f"[{self.origin}] reply:", style="term.dim"))

    def begin_round(self) -> None:
        self.stream.begin()

    def delta(self, text: str) -> None:
        self.stream.delta(text)

    def end_round(self) -> None:
        self.stream.end()

    def note(self, text: str) -> None:
        self.stream.note(f"[{self.origin}] {text}")

    def plan(self, checklist: str, summary: str) -> None:
        self.stream.note(f"[{self.origin}] {summary}")

    def finish(self, text: str) -> None:
        self.stream.finish(text)

    def fail(self, text: str) -> None:
        self.stream.note(f"[{self.origin}] error: {text}")


class TerminalChannel:
    name = "terminal"

    def __init__(
        self,
        cfg: Config,
        agent: Any,
        telegram: Any = None,
        model_info: dict[str, Any] | None = None,
        console: Console | None = None,
        read_input: Callable[[], str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.agent = agent
        self.telegram = telegram
        self.model_info = model_info or {}
        self.console = console or build_console()
        self.mirror = TerminalMirror(self.console, "telegram")
        self._read_input = read_input
        self._terminal_input = TerminalInput()

    def _read_line(self, continuation: bool = False) -> str:
        if self._read_input is not None:
            return self._read_input()
        marker = "...>" if continuation else "you>"
        if not sys.stdin.isatty():
            return self.console.input(f"[term.prompt]{marker}[/] ")
        return self._terminal_input.read(marker)

    # -- output helpers ----------------------------------------------
    def once_reply(self) -> TerminalReply:
        return TerminalReply(self.console)

    def _banner(self) -> None:
        name = display_name(self.cfg.project_dir)
        capabilities = self.model_info.get("capabilities") or []
        context = self.model_info.get("context_length")
        details = [self.cfg.model]
        if capabilities:
            details.append("capabilities: " + ", ".join(str(item) for item in capabilities))
        if context:
            details.append(f"context: {context:,}")
        telegram = (
            f"on ({len(self.cfg.telegram_allow_from)} allowed user)"
            if self.telegram is not None
            else "off"
        )
        self.console.print()
        self.console.print(Text.assemble((name, "term.heading"), (" · mini-agent", "term.dim")))
        self.console.print(Text("  " + " · ".join(details), style="term.dim"))
        self.console.print(Text(f"  workspace: {self.cfg.workspace_dir}", style="term.dim"))
        self.console.print(
            Text(
                f"  session: {self.agent.session.count()} messages · telegram: {telegram}",
                style="term.dim",
            )
        )
        self.console.print(Text("  /help for commands · /exit to quit", style="term.dim"))
        self.console.print(
            Text(
                "  paste multi-line text, then Enter · Alt+Enter adds a line",
                style="term.dim",
            )
        )
        self.console.print()

    # -- commands ----------------------------------------------------
    def _command(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        command = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if command in {"/exit", "/quit"}:
            return False
        if command == "/help":
            self.console.print(
                Text.assemble(
                    ("/new     ", "term.heading"),
                    "start a new session (clears the conversation)\n",
                    ("/stop    ", "term.heading"),
                    "stop the turn that is running\n",
                    ("/plan    ", "term.heading"),
                    "show the current plan; /plan clear removes it\n",
                    ("/paste   ", "term.heading"),
                    "send a multi-line paste on terminals without bracketed paste\n",
                    ("/status  ", "term.heading"),
                    "model, session and workspace details\n",
                    ("/exit    ", "term.heading"),
                    "quit\n",
                    "Paste multi-line text, then Enter to send it as one message. "
                    "Alt+Enter adds a line while composing. In /paste, finish with a "
                    "line containing only '.'. Ctrl+C cancels the running turn. "
                    "Images can be sent through Telegram.",
                )
            )
        elif command == "/new":
            self.agent.new_session()
            self.console.print(Text("New session started.", style="markdown.body"))
        elif command == "/stop":
            self.agent.cancel.set()
            self.console.print(Text("Stopping.", style="term.note"))
        elif command == "/plan":
            if rest.lower() in {"clear", "reset"}:
                self.agent.clear_plan()
                self.console.print(Text("Plan cleared.", style="term.note"))
            elif rest:
                self.console.print(Text("Usage: /plan or /plan clear", style="term.error"))
            else:
                self.console.print(Text(self.agent.plan_text(), style="markdown.body"))
        elif command == "/paste":
            self._read_paste()
        elif command == "/status":
            self.console.print(Text(self.agent.status_text(), style="markdown.body"))
        else:
            self.console.print(Text(f"Unknown command {command!r}. Try /help.", style="term.error"))
        return True

    def _read_paste(self) -> None:
        """Collect lines until a lone '.', then send them as one message."""
        self.console.print(
            Text("Paste now. Finish with a line containing only '.'", style="term.note")
        )
        lines: list[str] = []
        while True:
            try:
                line = self._read_line(continuation=True)
            except KeyboardInterrupt:
                self.console.print(Text("[paste cancelled]", style="term.note"))
                return
            except EOFError:
                break
            if line.strip() == ".":
                break
            lines.append(line)
        text = "\n".join(lines).strip("\n")
        if not text.strip():
            self.console.print(Text("[nothing to send]", style="term.note"))
            return
        self.console.print(
            Text(f"[sending {len(lines)} line(s) as one message]", style="term.note")
        )
        try:
            self.agent.submit(text, [], "terminal", TerminalReply(self.console))
        except KeyboardInterrupt:
            self.agent.cancel.set()
            self.console.print(Text("[cancelled]", style="term.note"))

    # -- loop --------------------------------------------------------
    def run(self) -> None:
        self._banner()
        while True:
            try:
                raw = self._read_line()
            except KeyboardInterrupt:
                if self.agent.busy:
                    self.agent.cancel.set()
                    self.console.print(Text("[cancelling]", style="term.note"))
                else:
                    self.console.print(
                        Text("(/exit quits; Ctrl+C stops a running turn)", style="term.note")
                    )
                continue
            except EOFError:
                self.console.print()
                return

            line = raw.strip()
            if not line:
                continue
            if line.startswith("/") and "\n" not in line:
                if not self._command(line):
                    return
                continue
            try:
                self.agent.submit(line, [], "terminal", TerminalReply(self.console))
            except KeyboardInterrupt:
                # Safety net; submit normally handles the interrupt itself.
                self.agent.cancel.set()
                self.console.print(Text("[cancelled]", style="term.note"))


__all__ = ["TerminalChannel", "TerminalReply", "TerminalMirror"]
