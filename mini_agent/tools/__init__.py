"""Tool registry."""

from __future__ import annotations

from . import files, plan, search, shell, web
from .base import Tool, ToolContext, ToolError, ToolOutcome, ToolRunner
from .shell import make_tool as make_shell_tool

__all__ = [
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolOutcome",
    "ToolRunner",
    "build_tools",
]


def build_tools() -> list[Tool]:
    from ..runtime import detect_shell

    shell_tool = make_shell_tool(detect_shell().label)
    return [*files.TOOLS, shell_tool, *search.TOOLS, *web.TOOLS, *plan.TOOLS]
