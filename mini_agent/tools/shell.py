"""Shell tool. One fresh process per call."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time

from pydantic import BaseModel, ConfigDict, Field

from .base import Tool, ToolContext, ToolError
from .paths import resolve_path

_PS_PRELUDE = (
    "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n"
    "$OutputEncoding = [Console]::OutputEncoding\n"
    "$PSDefaultParameterValues['Out-File:Encoding'] = 'utf8'\n"
)

_PS_EPILOGUE = "\nif ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }\n"

# A .env file named as a path. This deliberately ignores "$env:NAME" and
# "process.env.NAME"; it is a tripwire, not a sandbox.
_ENV_FILE = re.compile(r"(?<![\w.\-])\.env(?:\.(?!env\b)[\w.\-]+)?(?![\w\-])", re.I)


def references_env_file(command: str) -> bool:
    return bool(_ENV_FILE.search(command))


class BashInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    command: str = Field(min_length=1, description="Command to run.")
    cwd: str = Field(
        default="",
        description="Folder to run in. Defaults to the working folder.",
    )
    timeout: int = Field(
        default=0,
        ge=0,
        le=600,
        description="Seconds before the command is killed. 0 uses the default (120).",
    )


def _kill_tree(process: subprocess.Popen) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                timeout=15,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        process.kill()
    except OSError:
        pass


def _drain(process: subprocess.Popen) -> tuple[str, str]:
    try:
        out, err = process.communicate(timeout=15)
    except subprocess.TimeoutExpired:
        return "", ""
    return out or "", err or ""


def _run(args: BashInput, ctx: ToolContext) -> str:
    cfg = ctx.cfg
    if references_env_file(args.command):
        raise ToolError(
            "[blocked] This command references the .env file, which holds credentials. "
            "Edit it yourself outside the assistant."
        )
    cwd = resolve_path(cfg, args.cwd) if args.cwd else cfg.workspace_dir
    if not cwd.is_dir():
        raise ToolError(f"[not a folder] {cwd}")
    timeout = min(max(args.timeout or cfg.bash_timeout, 1), cfg.bash_max_timeout)

    if os.name == "nt":
        program = ctx.shell.program
        if ctx.shell.kind == "powershell":
            script = _PS_PRELUDE + args.command + _PS_EPILOGUE
            launch = [program, "-NoProfile", "-NonInteractive", "-Command", script]
        else:
            launch = [program, "-c", args.command]
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        process = subprocess.Popen(
            launch,
            cwd=cwd,
            env=cfg.clean_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
    else:
        process = subprocess.Popen(
            [ctx.shell.program, "-c", args.command],
            cwd=cwd,
            env=cfg.clean_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )

    cancelled = False
    timed_out = False
    out = ""
    err = ""
    deadline = time.monotonic() + timeout
    while True:
        if ctx.cancel is not None and ctx.cancel.is_set():
            cancelled = True
            _kill_tree(process)
            out, err = _drain(process)
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            _kill_tree(process)
            out, err = _drain(process)
            break
        try:
            out, err = process.communicate(timeout=min(0.5, remaining))
            break
        except subprocess.TimeoutExpired:
            continue

    parts: list[str] = []
    if cancelled:
        parts.append("[cancelled] The command was stopped by the user.")
    elif timed_out:
        parts.append(f"[timeout] The command exceeded {timeout}s and was killed.")
    if out.strip():
        parts.append(out.rstrip())
    if err.strip():
        parts.append("[stderr]\n" + err.rstrip())
    if process.returncode not in (0, None) and not timed_out and not cancelled:
        parts.append(f"[exit code {process.returncode}]")
    return "\n".join(parts) if parts else "No output."


def make_tool(shell_label: str) -> Tool:
    return Tool(
        name="bash",
        description=(
            f"Run a shell command. The shell is {shell_label}; every call starts a fresh process, "
            "so the working folder, environment variables and shell state do not persist. "
            "Commands start in the working folder; use cwd for another folder. "
            "Default timeout 120 seconds (maximum 600). Prefer non-interactive flags. "
            "The user can stop a running command with /stop."
        ),
        parameters=BashInput,
        function=_run,
    )
