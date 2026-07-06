from pathlib import Path

import pytest

from enzyagent.cli import _run_lifecycle_hooks
from enzyagent.context import load_project_context
from enzyagent.settings import RuntimeSettings


def test_project_context_loads_agent_and_memory(tmp_path: Path) -> None:
    (tmp_path / "AGENT.md").write_text("Project instructions", encoding="utf-8")
    memory_dir = tmp_path / ".easy-agent"
    memory_dir.mkdir()
    (memory_dir / "memory.md").write_text("- Useful memory\n", encoding="utf-8")

    context = load_project_context(tmp_path)

    assert "Project instructions" in context
    assert "Useful memory" in context


def test_lifecycle_hooks_run_and_can_be_disabled(tmp_path: Path) -> None:
    log = tmp_path / "hook.log"
    settings = RuntimeSettings(
        raw={
            "hooks": {
                "SessionStart": [
                    {"hooks": [{"command": f"python -c \"open('{log}', 'w').write('started')\""}]}
                ]
            }
        }
    )

    _run_lifecycle_hooks(settings, "SessionStart", {"session_id": "s1"}, tmp_path)

    assert log.read_text(encoding="utf-8") == "started"

    log.unlink()
    disabled = RuntimeSettings(raw={**settings.raw, "disableAllHooks": True})
    _run_lifecycle_hooks(disabled, "SessionStart", {"session_id": "s1"}, tmp_path)
    assert not log.exists()


def test_lifecycle_hook_block_exits(tmp_path: Path) -> None:
    settings = RuntimeSettings(
        raw={
            "hooks": {
                "UserPromptSubmit": [
                    {"hooks": [{"command": "python -c \"import sys; sys.exit(2)\""}]}
                ]
            }
        }
    )

    with pytest.raises(SystemExit):
        _run_lifecycle_hooks(settings, "UserPromptSubmit", {"prompt": "x"}, tmp_path)
