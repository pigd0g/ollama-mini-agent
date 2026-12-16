"""Configuration loading.

The assistant's identity and personality are files supplied by the user
(``IDENTITY.md``, ``SOUL.md``, ``USER.md``). Nothing about them is hardcoded.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

REQUIRED_FILES = ("IDENTITY.md", "SOUL.md", "USER.md")

MEMORY_TEMPLATE = """# Long-term Memory

Durable facts that should survive sessions: who the user is, where they keep
projects and notes, tools they use, and standing preferences.

## Setup

## Projects and locations

## Notes
"""

_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.I)
_THINK_WORDS = {
    "false": False,
    "no": False,
    "off": False,
    "0": False,
    "true": True,
    "yes": True,
    "on": True,
    "1": True,
}
_TRUE_WORDS = {"1", "true", "yes", "on"}
_FALSE_WORDS = {"0", "false", "no", "off"}

# Positive integer settings that can be overridden as MINI_AGENT_<NAME>.
INT_SETTINGS = (
    "max_rounds",
    "bash_timeout",
    "bash_max_timeout",
    "read_limit",
    "read_max_bytes",
    "grep_max_hits",
    "web_search_results",
    "read_url_limit",
    "compact_at_tokens",
    "compact_keep_turns",
    "image_max_side",
    "image_max_count",
    "image_context_count",
    "image_max_bytes",
    "tool_output_limit",
)
BOOL_SETTINGS = ("allow_private_urls", "restrict_project_writes")


class ConfigError(RuntimeError):
    """Raised when the environment is not usable."""


def find_project_dir() -> Path:
    """Locate the folder that holds .env and the identity files."""
    override = os.environ.get("MINI_AGENT_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()

    package_parent = Path(__file__).resolve().parent.parent
    if (package_parent / "pyproject.toml").is_file() or any(
        (package_parent / name).is_file() for name in REQUIRED_FILES
    ):
        return package_parent.resolve()
    return Path.cwd().resolve()


def _parse_think(raw: str | None) -> bool | str | None:
    if raw is None:
        return None
    value = raw.strip()
    if not value:
        return None
    if value.lower() in _THINK_WORDS:
        return _THINK_WORDS[value.lower()]
    return value


def _parse_allow_list(raw: str) -> tuple[str, ...]:
    entries = [part for part in re.split(r"[,\s]+", raw.strip()) if part]
    ids: list[str] = []
    for entry in entries:
        value = entry.lstrip("@").strip()
        if not value:
            continue
        if not value.isdigit():
            raise ConfigError(
                "TELEGRAM_ALLOW_FROM must contain numeric Telegram user IDs, "
                f"separated by commas. Got {entry!r}."
            )
        ids.append(value)
    return tuple(dict.fromkeys(ids))


def env_overrides() -> dict[str, object]:
    """Read MINI_AGENT_<SETTING> overrides for numeric and boolean settings."""
    overrides: dict[str, object] = {}
    for name in INT_SETTINGS:
        raw = os.environ.get(f"MINI_AGENT_{name.upper()}")
        if raw is None or not raw.strip():
            continue
        try:
            value = int(raw.strip())
        except ValueError as error:
            raise ConfigError(
                f"MINI_AGENT_{name.upper()} must be an integer, got {raw!r}."
            ) from error
        if value <= 0:
            raise ConfigError(f"MINI_AGENT_{name.upper()} must be positive.")
        overrides[name] = value
    for name in BOOL_SETTINGS:
        raw = os.environ.get(f"MINI_AGENT_{name.upper()}")
        if raw is None or not raw.strip():
            continue
        word = raw.strip().lower()
        if word in _TRUE_WORDS:
            overrides[name] = True
        elif word in _FALSE_WORDS:
            overrides[name] = False
        else:
            raise ConfigError(
                f"MINI_AGENT_{name.upper()} must be true or false, got {raw!r}."
            )
    return overrides


def _secret_values() -> tuple[str, ...]:
    values = {
        value.strip()
        for key, value in os.environ.items()
        if value and len(value.strip()) >= 8 and _SECRET_NAME.search(key)
    }
    return tuple(sorted(values))


@dataclass
class Config:
    project_dir: Path
    workspace_dir: Path
    runtime_dir: Path
    model: str
    ollama_host: str | None = None
    think: bool | str | None = None
    telegram_token: str = ""
    telegram_allow_from: tuple[str, ...] = ()
    secret_values: tuple[str, ...] = ()
    allow_private_urls: bool = False
    restrict_project_writes: bool = True

    max_rounds: int = 40
    bash_timeout: int = 120
    bash_max_timeout: int = 600
    read_limit: int = 60_000
    read_max_bytes: int = 2_000_000
    grep_max_hits: int = 200
    web_search_results: int = 5
    read_url_limit: int = 50_000
    compact_at_tokens: int = 150_000
    compact_keep_turns: int = 8
    image_max_side: int = 2048
    image_max_count: int = 4
    image_context_count: int = 8
    image_max_bytes: int = 20 * 1024 * 1024
    tool_output_limit: int = 30_000

    @property
    def env_file(self) -> Path:
        return self.project_dir / ".env"

    @property
    def identity_path(self) -> Path:
        return self.project_dir / "IDENTITY.md"

    @property
    def soul_path(self) -> Path:
        return self.project_dir / "SOUL.md"

    @property
    def user_path(self) -> Path:
        return self.project_dir / "USER.md"

    @property
    def skills_dir(self) -> Path:
        return self.project_dir / "skills"

    @property
    def memory_path(self) -> Path:
        return self.workspace_dir / "MEMORY.md"

    @property
    def inbox_dir(self) -> Path:
        return self.workspace_dir / "inbox"

    @property
    def session_path(self) -> Path:
        return self.runtime_dir / "session.json"

    @property
    def log_path(self) -> Path:
        return self.runtime_dir / "log.jsonl"

    @property
    def telegram_state_path(self) -> Path:
        return self.runtime_dir / "telegram.json"

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.telegram_token and self.telegram_allow_from)

    def missing_required_files(self) -> list[Path]:
        return [p for p in (self.identity_path, self.soul_path, self.user_path) if not p.is_file()]

    def ensure_layout(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        if not self.memory_path.exists():
            self.memory_path.write_text(MEMORY_TEMPLATE, encoding="utf-8")

    def clean_env(self) -> dict[str, str]:
        """Environment for shell commands, without anything that looks secret.

        Names are filtered, and so are values: a credential copied into
        ``MYCREDS`` is removed even though its name looks harmless.
        """
        env: dict[str, str] = {}
        for key, value in os.environ.items():
            if _SECRET_NAME.search(key):
                continue
            if any(secret in value for secret in self.secret_values):
                continue
            env[key] = value
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["NO_COLOR"] = "1"
        return env


def load_config() -> Config:
    project = find_project_dir()
    env_file = project / ".env"
    if env_file.is_file():
        # The project .env is authoritative. A stray OLLAMA_HOST in the shell
        # (common when a local Ollama is installed) must not redirect the bot.
        load_dotenv(env_file, override=True)

    model = os.environ.get("OLLAMA_MODEL", "").strip()
    if not model:
        raise ConfigError("OLLAMA_MODEL is not set. Add it to .env or the environment.")
    if not os.environ.get("OLLAMA_API_KEY", "").strip():
        raise ConfigError("OLLAMA_API_KEY is not set. Add it to .env or the environment.")

    host = os.environ.get("OLLAMA_HOST", "").strip() or None
    think = _parse_think(os.environ.get("MINI_AGENT_THINK"))
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    allow = _parse_allow_list(os.environ.get("TELEGRAM_ALLOW_FROM", ""))

    if token and not re.fullmatch(r"\d+:[A-Za-z0-9_-]{20,}", token):
        raise ConfigError("TELEGRAM_BOT_TOKEN does not look like a Telegram bot token.")
    if token and not allow:
        raise ConfigError(
            "TELEGRAM_BOT_TOKEN is set but TELEGRAM_ALLOW_FROM is empty. "
            "Add your numeric Telegram user ID."
        )

    overrides = env_overrides()
    return Config(
        project_dir=project,
        workspace_dir=project / "workspace",
        runtime_dir=project / ".runtime",
        model=model,
        ollama_host=host,
        think=think,
        telegram_token=token,
        telegram_allow_from=allow,
        secret_values=_secret_values(),
        **overrides,
    )
