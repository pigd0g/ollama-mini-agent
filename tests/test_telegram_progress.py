from __future__ import annotations

import threading
from types import SimpleNamespace

from mini_agent.channels.telegram import TelegramChannel, TelegramError, TelegramReply
from mini_agent.config import Config
from mini_agent.journal import Journal


def _channel(project: Config, journal: Journal) -> TelegramChannel:
    agent = SimpleNamespace(
        busy=False,
        cancel=threading.Event(),
        new_session=lambda: None,
        status_text=lambda: "status",
        submit=lambda *args, **kwargs: None,
        plan_text=lambda: "",
        clear_plan=lambda: None,
    )
    return TelegramChannel(project, agent, journal)


def _capture(channel: TelegramChannel) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []

    def send(chat_id, text, *, wait=True):
        events.append(("send", text))
        return 100 + len(events)

    def edit(chat_id, message_id, text, *, wait=True):
        events.append(("edit", text))
        return True

    def delete(chat_id, message_id):
        events.append(("delete", message_id))
        return True

    channel.send_message = send
    channel.edit_message = edit
    channel.delete_message = delete
    return events


def test_progress_message_lifecycle(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    events = _capture(channel)
    reply = TelegramReply(channel, 7)

    reply.begin_round()
    assert events == [], "no status before the first tool"

    reply.delta("partial text")
    assert events == [], "no draft text in progress mode"

    reply.tool_started("grep", "API_KEY")
    assert events[0][0] == "send"
    status = str(events[0][1])
    assert "Working…" in status
    assert "Searching files: API_KEY" in status

    reply.finish("All done.")
    kinds = [kind for kind, _ in events]
    assert kinds[-2:] == ["delete", "send"]
    assert events[-1] == ("send", "All done.")
    assert channel._statuses == set()


def test_begin_round_updates_thinking(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    events = _capture(channel)
    reply = TelegramReply(channel, 7)

    reply.tool_started("bash", "pytest -q")
    reply._last_status = 0.0
    reply.begin_round()

    assert events[-1][0] == "edit"
    assert "Thinking" in str(events[-1][1])


def test_plan_update_replaces_status(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    events = _capture(channel)
    reply = TelegramReply(channel, 7)

    reply.tool_started("plan", "")
    before = len(events)
    reply.plan("- [x] a\n- [ ] b", "1 of 2 steps done · next: b")

    assert events[before][0] == "edit"
    assert "Plan 1 of 2 steps done" in str(events[before][1])


def test_long_final_answer_is_split(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    events = _capture(channel)
    reply = TelegramReply(channel, 7)
    text = "x" * 5000

    reply.tool_started("bash", "ls")
    reply.finish(text)

    sends = [str(payload) for kind, payload in events if kind == "send"]
    assert len(sends) >= 3  # status + at least two chunks
    assert "".join(sends[1:]) == text


def test_cancelled_deletes_status(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    events = _capture(channel)
    reply = TelegramReply(channel, 7)

    reply.tool_started("bash", "pytest")
    reply.cancelled()

    assert [kind for kind, _ in events] == ["send", "delete"]


def test_fail_deletes_status_then_reports(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    events = _capture(channel)
    reply = TelegramReply(channel, 7)

    reply.tool_started("bash", "pytest")
    reply.fail("boom")

    assert events[-2][0] == "delete"
    assert events[-1] == ("send", "[error] boom")


def test_delete_message_handles_missing(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)

    def fake_call(method, **params):
        raise TelegramError("Bad Request: message to delete not found", 400)

    channel._call = fake_call
    assert channel.delete_message(1, 2) is True


def test_delete_all_statuses_on_shutdown(project: Config, journal: Journal) -> None:
    channel = _channel(project, journal)
    deleted: list[tuple[int, int]] = []
    channel.delete_message = lambda chat_id, message_id: deleted.append(
        (chat_id, message_id)
    ) or True
    channel.track_status(1, 10)
    channel.track_status(1, 11)

    channel.delete_all_statuses()

    assert sorted(deleted) == [(1, 10), (1, 11)]
