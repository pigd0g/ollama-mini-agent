"""Entry point: terminal chat plus the optional Telegram channel."""

from __future__ import annotations

import argparse
import sys
import time

from .agent import Agent
from .channels.terminal import TerminalChannel
from .channels.telegram import TelegramChannel
from .config import ConfigError, load_config
from .context import ContextBuilder
from .journal import Journal
from .llm import LLM
from .session import Session
from .tools import ToolContext, ToolRunner


def _reconfigure_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def build_agent(
    cfg, with_telegram: bool = True
) -> tuple[Agent, TerminalChannel, TelegramChannel | None]:
    journal = Journal(cfg.log_path)
    llm = LLM(cfg)
    session = Session.load(cfg.session_path, journal)
    tool_context = ToolContext(cfg=cfg, client=llm.client)
    runner = ToolRunner(cfg, tool_context, journal)
    agent = Agent(cfg, llm, session, ContextBuilder(cfg), runner, journal)

    telegram = (
        TelegramChannel(cfg, agent, journal)
        if with_telegram and cfg.telegram_enabled
        else None
    )
    terminal = TerminalChannel(cfg, agent, telegram, model_info=llm.model_info())
    agent.mirror = terminal.mirror
    return agent, terminal, telegram


def main(argv: list[str] | None = None) -> int:
    _reconfigure_console()
    parser = argparse.ArgumentParser(
        prog="mini-agent",
        description="A small terminal and Telegram assistant powered by Ollama Cloud.",
    )
    parser.add_argument(
        "--once",
        metavar="MESSAGE",
        help="run one turn with this message, print the reply and exit",
    )
    parser.add_argument(
        "--no-telegram",
        action="store_true",
        help="do not start Telegram even when it is configured",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="do not run the terminal chat; keep Telegram running until stopped",
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config()
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    missing = cfg.missing_required_files()
    if missing:
        print(
            "error: missing required files: " + ", ".join(str(path) for path in missing),
            file=sys.stderr,
        )
        return 2

    cfg.ensure_layout()
    agent, terminal, telegram = build_agent(cfg, with_telegram=not args.no_telegram)

    if args.once:
        try:
            agent.submit(args.once, [], "terminal", terminal.once_reply())
        finally:
            agent.shutdown()
        return 0

    headless = args.headless or (telegram is not None and not sys.stdin.isatty())
    if args.headless and telegram is None:
        print(
            "error: --headless needs Telegram. Set TELEGRAM_BOT_TOKEN and TELEGRAM_ALLOW_FROM.",
            file=sys.stderr,
        )
        return 2

    started = None
    if telegram is not None:
        telegram.start()
        started = telegram
    try:
        if headless:
            print(
                f"mini-agent headless · model {cfg.model} · telegram on · "
                f"workspace {cfg.workspace_dir}",
                flush=True,
            )
            while True:
                time.sleep(1)
        else:
            terminal.run()
    except KeyboardInterrupt:
        return 130
    finally:
        if started is not None:
            started.stop()
        agent.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
