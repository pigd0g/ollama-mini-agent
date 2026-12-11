from __future__ import annotations

import json

from mini_agent.channels.telegram import _command_of, split_text, take_chunk
from mini_agent.compact import compact
from mini_agent.config import Config
from mini_agent.images import prepare_image
from mini_agent.journal import Journal
from mini_agent.session import Session
from mini_agent.tools.web import html_to_text


class SummaryLLM:
    def __init__(self, text: str = "SUMMARY", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[list[dict]] = []

    def complete(self, messages, **kwargs):
        self.calls.append(list(messages))
        if self.error is not None:
            raise self.error
        return self.text


def _history(turns: int) -> list[dict]:
    messages: list[dict] = []
    for index in range(turns):
        messages.append({"role": "user", "content": f"request {index}"})
        messages.append({"role": "assistant", "content": f"reply {index}"})
    return messages


def test_compact_keeps_recent_turns(project: Config, journal: Journal) -> None:
    project.compact_keep_turns = 3
    session = Session(path=project.session_path, journal=journal)
    session.messages = _history(6)
    session.prompt_tokens = 200_000
    llm = SummaryLLM()

    assert compact(session, project, llm, journal, None)
    assert session.summary == "SUMMARY"
    assert session.prompt_tokens == 0
    assert len(session.messages) == 6
    assert session.messages[0] == {"role": "user", "content": "request 3"}
    assert "Previous summary" not in llm.calls[0][1]["content"]
    assert "request 0" in llm.calls[0][1]["content"]

    reloaded = Session.load(project.session_path, journal)
    assert reloaded.summary == "SUMMARY"
    assert len(reloaded.messages) == 6


def test_compact_merges_previous_summary(project: Config, journal: Journal) -> None:
    project.compact_keep_turns = 1
    session = Session(path=project.session_path, journal=journal)
    session.messages = _history(3)
    session.summary = "OLD SUMMARY"
    llm = SummaryLLM("NEW SUMMARY")

    assert compact(session, project, llm, journal, None)
    assert "OLD SUMMARY" in llm.calls[0][1]["content"]
    assert session.summary == "NEW SUMMARY"


def test_compact_failure_keeps_history(project: Config, journal: Journal) -> None:
    project.compact_keep_turns = 1
    session = Session(path=project.session_path, journal=journal)
    session.messages = _history(3)
    before = list(session.messages)
    llm = SummaryLLM(error=RuntimeError("boom"))

    assert not compact(session, project, llm, journal, None)
    assert session.messages == before
    assert session.summary == ""


def test_compact_needs_enough_turns(project: Config, journal: Journal) -> None:
    project.compact_keep_turns = 5
    session = Session(path=project.session_path, journal=journal)
    session.messages = _history(3)
    assert not compact(session, project, SummaryLLM(), journal, None)


def test_split_text_respects_limit_and_fences() -> None:
    text = "intro\n\n```python\n" + "\n".join(f"line_{i} = {i}" for i in range(900)) + "\n```\n\nthanks"
    chunks = split_text(text, limit=1000)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= 1000
        fences = sum(1 for line in chunk.splitlines() if line.lstrip().startswith("```"))
        assert fences % 2 == 0, chunk[:200]
    assert "thanks" in chunks[-1]


def test_take_chunk_and_command_parsing() -> None:
    head, rest = take_chunk("a" * 50, limit=20)
    assert len(head) <= 20 and rest
    assert _command_of("/new@SomeBot extra") == "/new"
    assert _command_of("hello /new") == ""
    assert _command_of("/status") == "/status"


def test_prepare_image_resizes(project: Config) -> None:
    from PIL import Image

    source = project.workspace_dir / "big.png"
    Image.new("RGB", (3000, 1500), (200, 30, 30)).save(source)
    path = prepare_image(source.read_bytes(), ".png", project)
    assert path.parent == project.inbox_dir
    assert path.exists()
    with Image.open(path) as prepared:
        assert max(prepared.size) <= project.image_max_side


def test_prepare_image_keeps_small_png(project: Config) -> None:
    from PIL import Image

    source = project.workspace_dir / "small.png"
    Image.new("RGB", (120, 80), (10, 120, 200)).save(source)
    path = prepare_image(source.read_bytes(), ".png", project)
    assert path.suffix == ".png"


def test_html_to_text() -> None:
    html = "<html><head><style>p{}</style><script>var x=1</script></head><body><h1>Title</h1><p>Hello <b>world</b> &amp; friends</p></body></html>"
    text = html_to_text(html)
    assert "Title" in text and "Hello world & friends" in text
    assert "var x" not in text and "p{}" not in text


def test_journal_records_jsonl(project: Config, journal: Journal) -> None:
    journal.record("tool", name="bash", ok=True)
    line = project.log_path.read_text(encoding="utf-8").strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["event"] == "tool" and payload["name"] == "bash"
