"""Telegram channel: direct Bot API long polling, allowlisted private chats."""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..config import Config
from ..context import display_name
from ..fileio import atomic_write_text
from ..images import prepare_image
from ..journal import Journal
from .base import Reply

TELEGRAM_LIMIT = 4000
API_ROOT = "https://api.telegram.org"
QUEUE_LIMIT = 64

HELP_TEXT = """\
Send a message and it is answered here and in the terminal, in the same session.

/new     start a new session (clears the conversation)
/stop    stop the turn that is running
/plan    show the current plan; /plan clear removes it
/status  model, session and workspace details
/help    this list

Images: send a photo or an image file, optionally with a caption. Albums are
combined into one message."""

_IMAGE_MIME_PREFIX = "image/"


class TelegramError(Exception):
    def __init__(
        self,
        description: str,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(description)
        self.description = description
        self.status = status
        self.retry_after = retry_after


@dataclass
class Turn:
    chat_id: int
    text: str
    images: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Album:
    chat_id: int
    text: str
    images: list[dict[str, Any]]
    timer: threading.Timer


def _command_of(text: str) -> str:
    if not text.startswith("/"):
        return ""
    return text.split(maxsplit=1)[0].split("@", 1)[0].lower()


def _fence_open(text: str) -> bool:
    fences = sum(1 for line in text.split("\n") if line.lstrip().startswith("```"))
    return fences % 2 == 1


def take_chunk(text: str, limit: int = TELEGRAM_LIMIT) -> tuple[str, str]:
    """Take a head chunk that fits, keeping an open code fence balanced."""
    if len(text) <= limit:
        return text, ""
    budget = max(limit - 8, 1)
    cut = text.rfind("\n", budget // 2, budget)
    if cut == -1:
        cut = budget
    head, tail = text[:cut], text[cut:].lstrip("\n")
    if _fence_open(head):
        head += "\n```"
        tail = "```\n" + tail
    return head, tail


def split_text(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    text = text.strip("\n")
    if not text:
        return []
    chunks: list[str] = []
    while len(text) > limit:
        head, text = take_chunk(text, limit)
        chunks.append(head)
    if text:
        chunks.append(text)
    return chunks


class TelegramReply(Reply):
    """Streams into a draft message that is edited in place, then finalises it."""

    def __init__(self, channel: "TelegramChannel", chat_id: int) -> None:
        self.channel = channel
        self.chat_id = chat_id
        self._pending = ""
        self._draft_id: int | None = None
        self._last_edit = 0.0
        self._sent = False

    def delta(self, text: str) -> None:
        self._pending += text
        if len(self._pending) > TELEGRAM_LIMIT:
            self._flush_ready()
        elif time.monotonic() - self._last_edit >= 2.0:
            self._update_draft()

    def _update_draft(self) -> None:
        if not self._pending.strip():
            return
        text = self._pending[:TELEGRAM_LIMIT]
        if self._draft_id is None:
            message_id = self.channel.send_message(self.chat_id, text)
            self._draft_id = message_id
        else:
            self.channel.edit_message(self.chat_id, self._draft_id, text)
        self._last_edit = time.monotonic()
        self._sent = True

    def _flush_ready(self) -> None:
        while len(self._pending) > TELEGRAM_LIMIT:
            head, self._pending = take_chunk(self._pending)
            self._deliver(head)

    def _deliver(self, chunk: str) -> None:
        if self._draft_id is not None:
            if self.channel.edit_message(self.chat_id, self._draft_id, chunk):
                self._draft_id = None
                self._sent = True
                return
            self._draft_id = None
        self.channel.send_message(self.chat_id, chunk)
        self._sent = True

    def _finalize(self) -> None:
        pending = self._pending
        self._pending = ""
        if not pending.strip():
            self._draft_id = None
            return
        while len(pending) > TELEGRAM_LIMIT:
            head, pending = take_chunk(pending)
            self._deliver(head)
        if pending:
            self._deliver(pending)

    def begin_round(self) -> None:
        pass

    def end_round(self) -> None:
        self._finalize()

    def finish(self, text: str) -> None:
        if self._pending.strip() or self._draft_id is not None:
            self._finalize()
        elif text.strip() and not self._sent:
            for chunk in split_text(text):
                self.channel.send_message(self.chat_id, chunk)

    def fail(self, text: str) -> None:
        self._finalize()
        self.channel.send_message(self.chat_id, f"[error] {text}"[:TELEGRAM_LIMIT])


class TelegramChannel:
    name = "telegram"

    def __init__(self, cfg: Config, agent: Any, journal: Journal) -> None:
        self.cfg = cfg
        self.agent = agent
        self.journal = journal
        self._client = httpx.Client(
            base_url=f"{API_ROOT}/bot{cfg.telegram_token}",
            timeout=httpx.Timeout(connect=10.0, read=45.0, write=20.0, pool=30.0),
            follow_redirects=True,
        )
        self._stop = threading.Event()
        self._queue: queue.Queue[Turn] = queue.Queue(maxsize=QUEUE_LIMIT)
        self._threads: list[threading.Thread] = []
        self._offset = self._load_offset()
        self._albums: dict[str, _Album] = {}
        self._album_lock = threading.Lock()

    # -- persisted update offset -------------------------------------
    def _load_offset(self) -> int:
        try:
            data = json.loads(self.cfg.telegram_state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        offset = data.get("offset") if isinstance(data, dict) else None
        return offset if isinstance(offset, int) and offset >= 0 else 0

    def _save_offset(self) -> None:
        try:
            atomic_write_text(
                self.cfg.telegram_state_path,
                json.dumps({"offset": self._offset}, indent=1),
            )
        except OSError as error:
            self.journal.record("telegram_state_failed", error=str(error))

    # -- lifecycle ---------------------------------------------------
    def start(self) -> None:
        try:
            self._call("deleteWebhook", drop_pending_updates=False)
        except TelegramError as error:
            self.journal.record("telegram_webhook_failed", error=error.description)
        self._threads = [
            threading.Thread(target=self._poll_loop, name="telegram-poll", daemon=True),
            threading.Thread(target=self._worker, name="telegram-turn", daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._album_lock:
            for album in self._albums.values():
                album.timer.cancel()
            self._albums.clear()
        self._notify_queued_on_shutdown()
        for thread in self._threads:
            thread.join(timeout=3)
        try:
            self._client.close()
        except Exception:
            pass

    def _notify_queued_on_shutdown(self) -> None:
        counts: dict[int, int] = {}
        while True:
            try:
                turn = self._queue.get_nowait()
            except queue.Empty:
                break
            self._queue.task_done()
            counts[turn.chat_id] = counts.get(turn.chat_id, 0) + 1
        for chat_id, count in counts.items():
            self.send_message(
                chat_id,
                f"Shutting down: {count} queued message(s) were not handled. Please resend.",
            )

    # -- Bot API -----------------------------------------------------
    def _call(self, method: str, **params: Any) -> Any:
        try:
            response = self._client.post(method, json=params)
        except httpx.HTTPError as error:
            raise TelegramError(f"network error ({type(error).__name__})") from error
        data: dict[str, Any]
        try:
            parsed = response.json()
            data = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            data = {}
        if response.status_code == 200 and data.get("ok"):
            return data.get("result")
        parameters = data.get("parameters") or {}
        retry_after = parameters.get("retry_after")
        raise TelegramError(
            str(data.get("description") or f"HTTP {response.status_code}"),
            status=response.status_code,
            retry_after=float(retry_after) if isinstance(retry_after, (int, float)) else None,
        )

    def _retry_pause(self, error: TelegramError) -> bool:
        if error.retry_after is not None:
            time.sleep(min(max(error.retry_after, 0.5), 5.0))
            return True
        return False

    def send_message(self, chat_id: int, text: str) -> int | None:
        text = text[:TELEGRAM_LIMIT]
        if not text.strip():
            return None
        try:
            result = self._call(
                "sendMessage", chat_id=chat_id, text=text, disable_web_page_preview=True
            )
            return int((result or {}).get("message_id") or 0) or None
        except TelegramError as error:
            if self._retry_pause(error):
                try:
                    result = self._call(
                        "sendMessage",
                        chat_id=chat_id,
                        text=text,
                        disable_web_page_preview=True,
                    )
                    return int((result or {}).get("message_id") or 0) or None
                except TelegramError as second:
                    self.journal.record("telegram_send_failed", error=second.description)
                    return None
            if not (error.status == 400 and "message is not modified" in error.description):
                self.journal.record("telegram_send_failed", error=error.description)
            return None

    def edit_message(self, chat_id: int, message_id: int, text: str) -> bool:
        text = text[:TELEGRAM_LIMIT]
        if not text.strip():
            return False
        try:
            self._call(
                "editMessageText",
                chat_id=chat_id,
                message_id=message_id,
                text=text,
                disable_web_page_preview=True,
            )
            return True
        except TelegramError as error:
            if error.status == 400 and "message is not modified" in error.description:
                return True
            if self._retry_pause(error):
                try:
                    self._call(
                        "editMessageText",
                        chat_id=chat_id,
                        message_id=message_id,
                        text=text,
                        disable_web_page_preview=True,
                    )
                    return True
                except TelegramError:
                    return False
            self.journal.record("telegram_edit_failed", error=error.description)
            return False

    def _chat_action(self, chat_id: int) -> None:
        try:
            self._call("sendChatAction", chat_id=chat_id, action="typing")
        except TelegramError:
            pass

    def _safe_send(self, chat_id: int, text: str) -> None:
        for chunk in split_text(text):
            if not self.send_message(chat_id, chunk):
                return

    def _enqueue_turn(self, turn: Turn) -> bool:
        try:
            self._queue.put_nowait(turn)
            return True
        except queue.Full:
            self.journal.record("telegram_queue_full", chat_id=turn.chat_id)
            self.send_message(
                turn.chat_id,
                f"Queue is full ({QUEUE_LIMIT} messages). This message was dropped; try /stop first.",
            )
            return False

    def _clear_queue(self) -> int:
        dropped = 0
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return dropped
            self._queue.task_done()
            dropped += 1

    # -- polling -----------------------------------------------------
    def _poll_loop(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                updates = self._call(
                    "getUpdates",
                    timeout=10,
                    offset=self._offset,
                    allowed_updates=["message"],
                )
                backoff = 2.0
                for update in updates or []:
                    if not isinstance(update, dict):
                        continue
                    try:
                        new_offset = max(
                            self._offset, int(update.get("update_id") or 0) + 1
                        )
                    except (TypeError, ValueError):
                        new_offset = self._offset
                    if new_offset != self._offset:
                        # Acknowledge before the turn runs: a crash drops the
                        # message instead of replaying side-effecting tools.
                        self._offset = new_offset
                        self._save_offset()
                    try:
                        self._handle_update(update)
                    except Exception as error:
                        self.journal.record(
                            "telegram_update_failed",
                            error=f"{type(error).__name__}: {error}",
                        )
            except TelegramError as error:
                if error.status == 401:
                    self.journal.record(
                        "telegram_auth_failed",
                        error="the bot token was rejected",
                    )
                    print(
                        "warning: Telegram rejected the bot token; the channel is stopped.",
                        file=sys.stderr,
                        flush=True,
                    )
                    return
                if self._stop.is_set():
                    return
                self.journal.record("telegram_poll_failed", error=error.description)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)
            except Exception as error:
                self.journal.record(
                    "telegram_poll_failed", error=f"{type(error).__name__}: {error}"
                )
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 30.0)

    def _handle_update(self, update: dict[str, Any]) -> None:
        message = update.get("message")
        if not isinstance(message, dict):
            return
        chat = message.get("chat") or {}
        if chat.get("type") != "private":
            return
        chat_id = chat.get("id")
        if not isinstance(chat_id, int):
            return

        sender = message.get("from") or {}
        user_id = str(sender.get("id") or "")
        allowed = bool(user_id) and user_id in self.cfg.telegram_allow_from

        text = str(message.get("text") or message.get("caption") or "").strip()
        command = _command_of(text)
        if command:
            if not allowed:
                if command == "/start":
                    self.send_message(
                        chat_id,
                        f"Your Telegram user ID is {user_id}.\n"
                        "Ask the owner to add it to TELEGRAM_ALLOW_FROM.",
                    )
                return
            parts = text.split(maxsplit=1)
            rest = parts[1].strip() if len(parts) > 1 else ""
            self._handle_command(chat_id, command, rest)
            return

        if not allowed:
            return

        images = self._image_refs(message)
        if images:
            group = message.get("media_group_id")
            if group:
                self._enqueue_album(str(group), chat_id, text, images)
            else:
                self._enqueue_turn(
                    Turn(chat_id=chat_id, text=text or "Image attached.", images=images)
                )
            return
        if text:
            self._enqueue_turn(Turn(chat_id=chat_id, text=text))
        else:
            self.send_message(chat_id, "I can only read text and images.")

    def _handle_command(self, chat_id: int, command: str, rest: str = "") -> None:
        if command == "/start":
            name = display_name(self.cfg.project_dir)
            self.send_message(
                chat_id, f"{name} is connected.\n\nSend a message, an image, or /help."
            )
        elif command == "/help":
            self.send_message(chat_id, HELP_TEXT)
        elif command == "/new":
            dropped = self._clear_queue()
            self.agent.new_session()
            suffix = f" Dropped {dropped} queued message(s)." if dropped else ""
            self.send_message(chat_id, "Starting a new session." + suffix)
        elif command == "/stop":
            self.agent.cancel.set()
            dropped = self._clear_queue()
            suffix = f" Dropped {dropped} queued message(s)." if dropped else ""
            self.send_message(chat_id, "Stopped." + suffix)
        elif command == "/plan":
            if rest.lower() in {"clear", "reset"}:
                self.agent.clear_plan()
                self.send_message(chat_id, "Plan cleared.")
            elif rest:
                self.send_message(chat_id, "Usage: /plan or /plan clear")
            else:
                self.send_message(chat_id, self.agent.plan_text()[:TELEGRAM_LIMIT])
        elif command == "/status":
            self.send_message(chat_id, self.agent.status_text()[:TELEGRAM_LIMIT])
        else:
            self.send_message(chat_id, f"Unknown command {command!r}. Try /help.")

    # -- albums ------------------------------------------------------
    def _enqueue_album(
        self, group: str, chat_id: int, text: str, images: list[dict[str, Any]]
    ) -> None:
        with self._album_lock:
            album = self._albums.get(group)
            if album is None:
                timer = threading.Timer(1.2, self._flush_album, args=(group,))
                timer.daemon = True
                album = _Album(chat_id=chat_id, text=text, images=[], timer=timer)
                self._albums[group] = album
                timer.start()
            if text and not album.text:
                album.text = text
            album.images.extend(images)

    def _flush_album(self, group: str) -> None:
        with self._album_lock:
            album = self._albums.pop(group, None)
        if album is None:
            return
        images = album.images[: self.cfg.image_max_count]
        self._enqueue_turn(
            Turn(chat_id=album.chat_id, text=album.text or "Images attached.", images=images)
        )

    # -- images ------------------------------------------------------
    @staticmethod
    def _image_refs(message: dict[str, Any]) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = []
        photos = message.get("photo") or []
        if photos:
            best = max(
                photos,
                key=lambda item: int(item.get("width") or 0) * int(item.get("height") or 0),
            )
            refs.append(
                {
                    "file_id": best.get("file_id"),
                    "ext": ".jpg",
                    "size": int(best.get("file_size") or 0),
                }
            )
        document = message.get("document")
        if isinstance(document, dict) and str(document.get("mime_type") or "").startswith(
            _IMAGE_MIME_PREFIX
        ):
            original = Path(str(document.get("file_name") or "")).suffix or ".img"
            refs.append(
                {
                    "file_id": document.get("file_id"),
                    "ext": original,
                    "size": int(document.get("file_size") or 0),
                }
            )
        return [ref for ref in refs if ref.get("file_id")]

    def _download(self, ref: dict[str, Any]) -> tuple[bytes, str]:
        if int(ref.get("size") or 0) > self.cfg.image_max_bytes:
            raise ValueError("the image is too large for the Bot API")
        result = self._call("getFile", file_id=ref["file_id"])
        remote = str((result or {}).get("file_path") or "")
        if not remote:
            raise ValueError("Telegram did not return a file path")
        extension = Path(remote).suffix or str(ref.get("ext") or ".jpg")
        try:
            response = self._client.get(
                f"{API_ROOT}/file/bot{self.cfg.telegram_token}/{remote}",
                timeout=httpx.Timeout(60.0),
            )
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise ValueError(f"download failed ({type(error).__name__})") from error
        if len(response.content) > self.cfg.image_max_bytes:
            raise ValueError("the image is too large")
        return response.content, extension

    # -- turn worker -------------------------------------------------
    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                turn = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                if self.agent.busy:
                    self.send_message(turn.chat_id, "Queued behind the current turn.")
                self._chat_action(turn.chat_id)
                text = turn.text.strip() or "Image attached."
                stored: list[str] = []
                notes: list[str] = []
                for ref in turn.images[: self.cfg.image_max_count]:
                    try:
                        raw, extension = self._download(ref)
                        path = prepare_image(raw, extension, self.cfg)
                        stored.append(str(path.relative_to(self.cfg.workspace_dir)))
                        notes.append(f"[image saved at {path}]")
                    except Exception as error:
                        self.journal.record(
                            "telegram_image_failed",
                            error=f"{type(error).__name__}: {error}",
                        )
                        self.send_message(turn.chat_id, f"Could not load an image: {error}")
                if notes:
                    text = text + "\n\n" + "\n".join(notes)
                reply = TelegramReply(self, turn.chat_id)
                self.agent.submit(text, stored, "telegram", reply)
            except Exception as error:
                self.journal.record(
                    "telegram_turn_failed", error=f"{type(error).__name__}: {error}"
                )
                self.send_message(
                    turn.chat_id, f"Something went wrong: {type(error).__name__}"
                )
            finally:
                self._queue.task_done()
