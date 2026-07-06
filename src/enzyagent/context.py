from __future__ import annotations

from pathlib import Path


def load_project_context(workspace: Path) -> str:
    parts: list[str] = []
    for name in ("AGENT.md", "CLAUDE.md"):
        path = workspace / name
        if path.is_file():
            parts.append(f"# {name}\n{path.read_text(encoding='utf-8')}")
    memory_path = workspace / ".easy-agent" / "memory.md"
    if memory_path.is_file():
        parts.append(f"# Project memory\n{memory_path.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)
