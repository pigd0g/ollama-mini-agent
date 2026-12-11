"""Platform facts shared by the prompt and the shell tool."""

from __future__ import annotations

import platform
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Shell:
    kind: str  # "powershell" or "bash"
    program: str
    label: str


def detect_shell() -> Shell:
    if platform.system() == "Windows":
        program = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        label = "PowerShell 7" if Path(program).stem.lower() == "pwsh" else "Windows PowerShell"
        return Shell("powershell", program, label)
    program = shutil.which("bash") or "/bin/sh"
    return Shell("bash", program, "bash")


def platform_label() -> str:
    system = platform.system()
    name = "Windows" if system == "Windows" else "Linux" if system == "Linux" else system
    release = platform.release().strip()
    return f"{name} {release}".strip()


def today_line() -> str:
    now = datetime.now().astimezone()
    return now.strftime("%A %Y-%m-%d %Z (%z)")
