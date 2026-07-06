from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum


class PermissionMode(StrEnum):
    DEFAULT = "default"
    PLAN = "plan"
    AUTO = "auto"


READ_ONLY_TOOLS = {
    "read_file",
    "list_files",
    "grep",
    "web_fetch",
    "web_search",
    "weather",
    "task_list",
    "task_get",
    "list_mcp_resources",
    "read_mcp_resource",
}
MUTATING_TOOLS = {
    "write_file",
    "edit_file",
    "multi_edit",
    "run_shell",
    "run_powershell",
    "todo_write",
    "task_create",
    "task_update",
    "memory_write",
    "restore_file",
    "agent",
    "team_create",
    "team_delete",
    "send_message",
}


@dataclass(frozen=True)
class PermissionDecision:
    allowed: bool
    reason: str


PermissionCallback = Callable[[str, dict[str, object]], bool]


def decide_permission(
    tool_name: str,
    tool_input: dict[str, object],
    *,
    mode: PermissionMode,
    ask: PermissionCallback | None = None,
) -> PermissionDecision:
    if tool_name in READ_ONLY_TOOLS:
        return PermissionDecision(True, "read-only tool")

    if tool_name not in MUTATING_TOOLS:
        return PermissionDecision(False, f"unknown tool: {tool_name}")

    if mode is PermissionMode.PLAN:
        return PermissionDecision(False, "plan mode allows read-only tools only")

    if mode is PermissionMode.AUTO:
        return PermissionDecision(True, "auto mode")

    if ask is None:
        return PermissionDecision(False, "non-interactive default mode denied mutation")

    if ask(tool_name, tool_input):
        return PermissionDecision(True, "approved by user")

    return PermissionDecision(False, "rejected by user")
