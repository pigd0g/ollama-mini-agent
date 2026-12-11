from __future__ import annotations

import re
from io import StringIO

from mini_agent.render import MarkdownStream, build_console, render_markdown

SAMPLE = """# Session summary

The **main fix** is in `mini_agent/render.py`.

## Findings

- **Rendering:** headings and lists use the palette.
- A plain bullet with `inline` code.

1. **First step:** open the terminal.
2. **Second step:** run `uv run mini-agent`.

```powershell
uv run python -m mini_agent --once "hello"
Get-ChildItem workspace
```

| Tool | Purpose |
|---|---|
| `read_file` | Inspect source |
| `bash` | Run commands |

Long body text wraps cleanly at the terminal width so that no markdown syntax
characters ever leak into the output.
"""

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _render(text: str, width: int = 78, terminal: bool = False, color: str | None = None) -> tuple[str, str]:
    buffer = StringIO()
    kwargs: dict = {"file": buffer, "width": width, "force_terminal": terminal}
    if color:
        kwargs["color_system"] = color
    console = build_console(**kwargs)
    console.print(render_markdown(text))
    raw = buffer.getvalue()
    return raw, ANSI.sub("", raw)


def test_markdown_layout() -> None:
    raw, plain = _render(SAMPLE)
    lines = plain.splitlines()

    assert "Session summary" in lines[0]
    assert lines[0].startswith("Session summary"), "headings are left aligned"
    assert "## Findings" not in plain and "Findings" in plain
    assert "**main fix**" not in plain and "main fix" in plain
    assert "`mini_agent/render.py`" not in plain
    assert " • " not in plain and "•" not in plain
    assert any(line.startswith(" - Rendering:") for line in lines)
    assert any(re.match(r"^1\. First step:", line) for line in lines)
    assert any(re.match(r"^2\. Second step:", line) for line in lines)
    assert "```" not in plain
    assert "uv run python -m mini_agent" in plain
    assert all(char in plain for char in "┌┬┐├┼┤└┴┘─│")
    assert "| Tool |" not in plain and "Tool" in plain
    assert max(len(line) for line in lines) <= 78


def test_markdown_palette() -> None:
    raw, _ = _render("# Title\n\nUse `code`, **bold** and a list.\n\n- item\n\n1. one\n\n```sh\nls\n```\n\n| A | B |\n|---|---|\n| 1 | 2 |\n", terminal=True, color="truecolor")

    assert "38;2;201;160;255" in raw  # lavender headings
    assert "38;2;140;233;154" in raw  # green inline code
    assert "38;2;240;179;90" in raw  # amber bold / list markers
    assert "48;2;30;36;48" in raw  # slate code block background
    assert "38;2;91;101;115" in raw  # charcoal table borders


def test_narrow_table_wraps() -> None:
    table = (
        "| Alpha | Beta | Gamma |\n"
        "|---|---|---|\n"
        "| a long cell that needs to wrap somewhere sensible | another quite long cell | third cell |\n"
    )
    _, plain = _render(table, width=46)
    assert max(len(line) for line in plain.splitlines()) <= 46
    assert all(char in plain for char in "┌┬┐└┴┘")


def test_stream_without_terminal_renders_once() -> None:
    buffer = StringIO()
    console = build_console(file=buffer, width=70, force_terminal=False)
    stream = MarkdownStream(console, live=False)

    stream.begin()
    stream.delta("Hello **world**")
    stream.finish("Hello **world**")

    text = buffer.getvalue()
    assert text.count("Hello world") == 1
    assert "**" not in text


def test_stream_notes_flush_before_status() -> None:
    buffer = StringIO()
    console = build_console(file=buffer, width=70, force_terminal=False)
    stream = MarkdownStream(console, live=False)

    stream.begin()
    stream.delta("- working")
    stream.note("[bash: ls · ok]")
    stream.finish("")

    text = buffer.getvalue()
    assert " - working" in text
    assert text.index("working") < text.index("[bash: ls · ok]")


def test_live_stream_finishes() -> None:
    buffer = StringIO()
    console = build_console(file=buffer, width=70, force_terminal=True, color_system="truecolor")
    stream = MarkdownStream(console, live=True)

    stream.begin()
    stream.delta("# Title\n\nbody text")
    stream.finish("# Title\n\nbody text")

    plain = ANSI.sub("", buffer.getvalue())
    assert "Title" in plain and "body text" in plain


def test_stream_failure_and_duplicate_finish() -> None:
    buffer = StringIO()
    console = build_console(file=buffer, width=70, force_terminal=False)
    stream = MarkdownStream(console, live=False)
    stream.begin()
    stream.delta("text")
    stream.end()
    stream.finish("text")
    stream.fail("boom")

    text = buffer.getvalue()
    assert text.count("text") == 1
    assert "[error] boom" in text
