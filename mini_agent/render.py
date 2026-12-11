"""Terminal Markdown rendering with a fixed dark palette.

Headings are lavender, list markers and bold lead-ins amber, inline code bright
green, code blocks a slate panel, tables use box-drawing characters, and body
text is a light grey. Streaming replies are rendered live, then left in place
when the round ends.
"""

from __future__ import annotations

import time

from rich import box
from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.markdown import CodeBlock, Heading, ListItem, Markdown, TableElement
from rich.segment import Segment
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

CODE_BACKGROUND = "#1e2430"

PALETTE = Theme(
    {
        "markdown.body": "#d6dee8",
        "markdown.h1": "bold #c9a0ff",
        "markdown.h2": "bold #c9a0ff",
        "markdown.h3": "bold #c9a0ff",
        "markdown.h4": "bold #c9a0ff",
        "markdown.h5": "#c9a0ff",
        "markdown.h6": "dim #c9a0ff",
        "markdown.h7": "dim #c9a0ff",
        "markdown.strong": "bold #f0b35a",
        "markdown.emph": "italic #d6dee8",
        "markdown.em": "italic #d6dee8",
        "markdown.item": "#d6dee8",
        "markdown.item.bullet": "bold #f0b35a",
        "markdown.item.number": "bold #f0b35a",
        "markdown.code": "#8ce99a",
        "markdown.code_block": "#d6dee8 on #1e2430",
        "markdown.link": "#7cc7ff underline",
        "markdown.link_url": "dim #5f6b7a",
        "markdown.block_quote": "italic #9aa7b4",
        "markdown.hr": "#4b5563",
        "markdown.table.header": "bold #c9a0ff",
        "markdown.table.border": "#5b6573",
        "term.note": "dim #7a8694",
        "term.error": "bold #ff6b6b",
        "term.prompt": "bold #c9a0ff",
        "term.heading": "bold #c9a0ff",
        "term.dim": "dim #7a8694",
        "term.plan_active": "bold #f0b35a",
        "term.plan_done": "dim #8ce99a",
    }
)


def build_console(**kwargs: object) -> Console:
    options: dict[str, object] = {
        "theme": PALETTE,
        "highlight": False,
        "style": "markdown.body",
    }
    options.update(kwargs)
    return Console(**options)


class _SlateCodeBlock(CodeBlock):
    """A fenced block rendered on a slate background, width-filled."""

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        code = str(self.text).rstrip()
        yield Syntax(
            code,
            self.lexer_name or "text",
            theme=self.theme,
            word_wrap=True,
            padding=(0, 1),
            background_color=CODE_BACKGROUND,
        )


class _LeftHeading(Heading):
    """Headings are left aligned; rich centers level 1 by default."""

    LEVEL_ALIGN = {f"h{level}": "left" for level in range(1, 7)}


class _DashListItem(ListItem):
    """Bullets are amber hyphens; numbers keep their period."""

    def render_bullet(self, console: Console, options: ConsoleOptions) -> RenderResult:
        render_options = options.update(width=options.max_width - 3)
        lines = console.render_lines(self.elements, render_options, style=self.style)
        bullet_style = console.get_style("markdown.item.bullet", default="none")
        bullet = Segment(" - ", bullet_style)
        padding = Segment("   ", bullet_style)
        new_line = Segment("\n")
        for index, line in enumerate(lines):
            yield bullet if index == 0 else padding
            yield from line
            yield new_line

    def render_number(
        self,
        console: Console,
        options: ConsoleOptions,
        number: int,
        last_number: int,
    ) -> RenderResult:
        marker_width = len(f"{last_number}.") + 1
        render_options = options.update(width=options.max_width - marker_width)
        lines = console.render_lines(self.elements, render_options, style=self.style)
        number_style = console.get_style("markdown.item.number", default="none")
        numeral = Segment(f"{number}.".rjust(marker_width - 1) + " ", number_style)
        padding = Segment(" " * marker_width, number_style)
        new_line = Segment("\n")
        for index, line in enumerate(lines):
            yield numeral if index == 0 else padding
            yield from line
            yield new_line


class _BoxTableElement(TableElement):
    """Full box-drawing table borders instead of rich's plain separator."""

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        table = Table(
            box=box.SQUARE,
            pad_edge=True,
            style="markdown.table.border",
            show_edge=True,
            collapse_padding=False,
        )
        if self.header is not None and self.header.row is not None:
            for column in self.header.row.cells:
                heading = column.content.copy()
                heading.stylize("markdown.table.header")
                table.add_column(heading)
        if self.body is not None:
            for row in self.body.rows:
                table.add_row(*[element.content for element in row.cells])
        yield table


class AgentMarkdown(Markdown):
    elements = {
        **Markdown.elements,
        "heading_open": _LeftHeading,
        "list_item_open": _DashListItem,
        "table_open": _BoxTableElement,
        "fence": _SlateCodeBlock,
        "code_block": _SlateCodeBlock,
    }


def render_markdown(text: str) -> AgentMarkdown:
    return AgentMarkdown(
        text,
        code_theme="monokai",
        style="markdown.body",
        hyperlinks=True,
    )


class MarkdownStream:
    """Collect streamed Markdown, live-render it, then leave it in place."""

    def __init__(self, console: Console, *, live: bool = True) -> None:
        self.console = console
        self.live_enabled = live and console.is_terminal
        self._text = ""
        self._live: Live | None = None
        self._last_update = 0.0
        self._printed = False

    # -- internals ---------------------------------------------------
    def _start_live(self) -> None:
        self._live = Live(
            render_markdown(self._text),
            console=self.console,
            refresh_per_second=8,
            transient=False,
            vertical_overflow="visible",
        )
        self._live.start()
        self._last_update = time.monotonic()

    def _update_live(self, force: bool = False) -> None:
        if self._live is None:
            return
        now = time.monotonic()
        if force or now - self._last_update >= 0.1:
            self._live.update(render_markdown(self._text))
            self._last_update = now

    def _flush(self) -> None:
        text = self._text
        self._text = ""
        if not text.strip():
            if self._live is not None:
                self._live.stop()
                self._live = None
            return
        if self._live is not None:
            self._live.update(render_markdown(text))
            self._live.stop()
            self._live = None
        else:
            self.console.print(render_markdown(text))
        self._printed = True

    # -- public ------------------------------------------------------
    def begin(self) -> None:
        self._flush()
        self._printed = False
        self._last_update = 0.0

    def delta(self, text: str) -> None:
        self._text += text
        if not self.live_enabled or not self._text.strip():
            return
        if self._live is None:
            self._start_live()
        else:
            self._update_live()

    def end(self) -> None:
        self._flush()

    def note(self, text: str) -> None:
        self._flush()
        self.console.print(Text(text, style="term.note"))

    def finish(self, text: str) -> None:
        if not self._text.strip() and text.strip() and not self._printed:
            self._text = text
        self._flush()
        self.console.print()

    def fail(self, text: str) -> None:
        self._flush()
        self.console.print(Text(f"[error] {text}", style="term.error"))
