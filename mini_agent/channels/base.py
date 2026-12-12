"""Channel reply interfaces."""

from __future__ import annotations


class Reply:
    """Where a turn's output goes. Every method has a safe default."""

    def incoming(self, origin: str, text: str, images: int) -> None:
        pass

    def begin_round(self) -> None:
        pass

    def delta(self, text: str) -> None:
        pass

    def end_round(self) -> None:
        pass

    def note(self, text: str) -> None:
        pass

    def tool_started(self, name: str, detail: str) -> None:
        pass

    def cancelled(self) -> None:
        self.note("cancelled")

    def cleanup(self) -> None:
        pass

    def plan(self, checklist: str, summary: str) -> None:
        self.note(summary)

    def finish(self, text: str) -> None:
        pass

    def fail(self, text: str) -> None:
        self.note("error: " + text)


class FanoutReply(Reply):
    """Send output to several replies at once (a channel plus the terminal)."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = replies

    def incoming(self, origin: str, text: str, images: int) -> None:
        for reply in self.replies:
            reply.incoming(origin, text, images)

    def begin_round(self) -> None:
        for reply in self.replies:
            reply.begin_round()

    def delta(self, text: str) -> None:
        for reply in self.replies:
            reply.delta(text)

    def end_round(self) -> None:
        for reply in self.replies:
            reply.end_round()

    def note(self, text: str) -> None:
        for reply in self.replies:
            reply.note(text)

    def tool_started(self, name: str, detail: str) -> None:
        for reply in self.replies:
            reply.tool_started(name, detail)

    def cancelled(self) -> None:
        for reply in self.replies:
            reply.cancelled()

    def cleanup(self) -> None:
        for reply in self.replies:
            reply.cleanup()

    def plan(self, checklist: str, summary: str) -> None:
        for reply in self.replies:
            reply.plan(checklist, summary)

    def finish(self, text: str) -> None:
        for reply in self.replies:
            reply.finish(text)

    def fail(self, text: str) -> None:
        for reply in self.replies:
            reply.fail(text)
