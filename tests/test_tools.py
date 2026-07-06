from pathlib import Path

import pytest
import requests

from enzyagent.file_history import FileHistory
from enzyagent.mcp import McpRegistry
from enzyagent.permissions import PermissionMode
from enzyagent.state import RuntimeState
from enzyagent.tools import LocalToolRunner, ToolError


def test_read_and_edit_file(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("hello world", encoding="utf-8")
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    assert runner.run("read_file", {"path": "note.txt"}) == "hello world"
    assert (
        runner.run("edit_file", {"path": "note.txt", "old": "world", "new": "agent"})
        == "edited note.txt"
    )
    assert target.read_text(encoding="utf-8") == "hello agent"


def test_path_escape_is_rejected(tmp_path: Path) -> None:
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    with pytest.raises(ToolError, match="escapes workspace"):
        runner.run("read_file", {"path": "../outside.txt"})


def test_default_noninteractive_denies_write(tmp_path: Path) -> None:
    runner = LocalToolRunner(tmp_path)

    with pytest.raises(ToolError, match="denied"):
        runner.run("write_file", {"path": "x.txt", "content": "content"})


def test_multi_edit_task_memory_and_mcp(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("alpha beta gamma", encoding="utf-8")
    (tmp_path / ".mcp.json").write_text(
        '{"mcpServers":{"local":{"command":"python"}}}',
        encoding="utf-8",
    )
    state = RuntimeState()
    runner = LocalToolRunner(
        tmp_path,
        mode=PermissionMode.AUTO,
        runtime_state=state,
        mcp_registry=McpRegistry(tmp_path),
    )

    assert "applied 2 edit" in runner.run(
        "multi_edit",
        {
            "path": "note.txt",
            "edits": [{"old": "alpha", "new": "one"}, {"old": "gamma", "new": "three"}],
        },
    )
    assert target.read_text(encoding="utf-8") == "one beta three"
    assert runner.run("task_create", {"id": "t1", "description": "demo"}) == "created task t1"
    assert "t1" in runner.run("task_list", {})
    assert runner.run("memory_write", {"content": "remember"}) == "stored memory 1"
    assert "local" in runner.run("list_mcp_resources", {})


def test_memory_write_persists_to_project_memory(tmp_path: Path) -> None:
    state = RuntimeState.for_workspace(tmp_path)
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO, runtime_state=state)

    assert runner.run("memory_write", {"content": "keep this"}) == "stored memory 1"

    assert (tmp_path / ".easy-agent" / "memory.md").read_text(encoding="utf-8") == "- keep this\n"
    reloaded = RuntimeState.for_workspace(tmp_path)
    assert reloaded.memories == ["keep this"]


def test_task_records_persist_to_project_state(tmp_path: Path) -> None:
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    assert runner.run("task_create", {"id": "t1", "description": "demo"}) == "created task t1"
    assert (
        runner.run("task_update", {"id": "t1", "status": "completed", "result": "done"})
        == "updated task t1"
    )

    reloaded = RuntimeState.for_workspace(tmp_path)
    assert "t1\tcompleted\tdemo" in reloaded.list_tasks()
    assert reloaded.get_task("t1").result == "done"
    assert (tmp_path / ".easy-agent" / "tasks.json").is_file()


def test_agent_team_and_mailbox_tools_persist_state(tmp_path: Path) -> None:
    state = RuntimeState.for_workspace(tmp_path)
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO, runtime_state=state)

    assert runner.run("agent", {"name": "explore", "prompt": "inspect repo"}) == (
        "created task explore"
    )
    assert runner.run("team_create", {"team_name": "review"}) == "created task review"
    assert runner.run("send_message", {"to": "review", "message": "hello"}) == "message sent"

    reloaded = RuntimeState.for_workspace(tmp_path)
    assert "explore\tpending\tinspect repo" in reloaded.list_tasks()
    assert "review\tpending\tteam session" in reloaded.list_tasks()
    assert reloaded.memories == ["review: hello"]


def test_file_history_and_hooks(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    hook_log = tmp_path / "hook.log"
    target.write_text("before", encoding="utf-8")
    history = FileHistory(tmp_path)
    runner = LocalToolRunner(
        tmp_path,
        mode=PermissionMode.AUTO,
        file_history=history,
        hooks={
            "PostToolUse": [
                {
                    "matcher": "write_file",
                    "hooks": [{"command": f"python -c \"open('{hook_log}', 'w').write('ok')\""}],
                }
            ]
        },
    )

    runner.run("write_file", {"path": "note.txt", "content": "after"})

    assert target.read_text(encoding="utf-8") == "after"
    assert hook_log.read_text(encoding="utf-8") == "ok"
    snapshot_id = history.list_snapshots()[0].id
    assert runner.run("restore_file", {"snapshot_id": snapshot_id}) == "restored note.txt"
    assert target.read_text(encoding="utf-8") == "before"


def test_file_history_persists_index_across_instances(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("before", encoding="utf-8")
    first = FileHistory(tmp_path)

    snapshot = first.snapshot(target)
    target.write_text("after", encoding="utf-8")
    second = FileHistory(tmp_path)

    assert snapshot is not None
    assert snapshot.id in second.render_list()
    assert second.restore(snapshot.id) == "restored note.txt"
    assert target.read_text(encoding="utf-8") == "before"


def test_dangerous_shell_is_rejected(tmp_path: Path) -> None:
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    with pytest.raises(ToolError, match="dangerous"):
        runner.run("run_shell", {"command": "rm -rf /"})


def test_settings_env_additional_directories_and_gitignore(tmp_path: Path) -> None:
    extra = tmp_path / "extra"
    extra.mkdir()
    outside = extra / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("hidden", encoding="utf-8")
    runner = LocalToolRunner(
        tmp_path,
        mode=PermissionMode.AUTO,
        command_env={"DEMO_FLAG": "enabled"},
        additional_directories=[extra.resolve()],
        respect_gitignore=True,
    )

    assert runner.run("read_file", {"path": str(outside)}) == "outside"
    assert "ignored.txt" not in runner.run("list_files", {"path": "."})
    assert "enabled" in runner.run(
        "run_shell",
        {"command": "python -c 'import os; print(os.environ[\"DEMO_FLAG\"])'"},
    )

    runner.respect_gitignore = False
    assert "ignored.txt" in runner.run("list_files", {"path": "."})


def test_web_tool_network_errors_are_tool_errors(tmp_path: Path, monkeypatch) -> None:
    def fail_get(*args, **kwargs):
        raise requests.ConnectionError("network is unreachable")

    monkeypatch.setattr(requests, "get", fail_get)
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    with pytest.raises(ToolError, match="web_search failed"):
        runner.run("web_search", {"query": "weather"})

    with pytest.raises(ToolError, match="web_fetch failed"):
        runner.run("web_fetch", {"url": "https://example.com"})


def test_web_search_returns_readable_results(tmp_path: Path, monkeypatch) -> None:
    class Response:
        text = """
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fwuhan">
        武汉天气</a>
        <a class="result__snippet">武汉今日多云，气温 30°C。</a>
        """

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    result = runner.run("web_search", {"query": "武汉今天天气"})

    assert "Search results for: 武汉今天天气" in result
    assert "武汉天气" in result
    assert "https://example.com/wuhan" in result
    assert "武汉今日多云" in result


def test_weather_tool_returns_current_conditions(tmp_path: Path, monkeypatch) -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {
                "current_condition": [
                    {
                        "observation_time": "12:13 PM",
                        "weatherDesc": [{"value": "Clear"}],
                        "temp_C": "30",
                        "FeelsLikeC": "38",
                        "humidity": "79",
                        "precipMM": "0.0",
                        "windspeedKmph": "8",
                        "winddir16Point": "NE",
                    }
                ],
                "weather": [{"mintempC": "28", "maxtempC": "35"}],
            }

    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: Response())
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    result = runner.run("weather", {"location": "武汉"})

    assert "Weather for 武汉" in result
    assert "Condition: Clear" in result
    assert "Temperature: 30°C" in result
    assert "Feels like: 38°C" in result
    assert "Today: 28°C to 35°C" in result


def test_weather_tool_falls_back_to_tianqi_for_wuhan(tmp_path: Path, monkeypatch) -> None:
    class TianqiResponse:
        text = """
        <p class="now"><b>29</b><i>℃</i></p>
        <span><b>阴</b>26 ~ 30℃</span>
        <dd class="shidu"><b>空气质量：优</b><b>湿度：80%</b><b>风向：南风 3级</b></dd>
        """

        def raise_for_status(self) -> None:
            return None

    calls = []

    def get(url, *args, **kwargs):
        calls.append(url)
        if "wttr.in" in url:
            raise requests.ConnectionError("ssl eof")
        return TianqiResponse()

    monkeypatch.setattr(requests, "get", get)
    runner = LocalToolRunner(tmp_path, mode=PermissionMode.AUTO)

    result = runner.run("weather", {"location": "武汉"})

    assert len(calls) == 2
    assert "https://www.tianqi.com/wuhan/today/" in calls[1]
    assert "Condition: 阴" in result
    assert "Temperature: 29℃" in result
    assert "Today: 26 ~ 30℃" in result
    assert "湿度：80%" in result
