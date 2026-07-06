from pathlib import Path

import requests

from enzyagent.cli import _extract_weather_location, _handle_builtin, _maybe_answer_weather_prompt
from enzyagent.config import AgentConfig
from enzyagent.file_history import FileHistory
from enzyagent.permissions import PermissionMode
from enzyagent.session import SessionStore
from enzyagent.settings import RuntimeSettings
from enzyagent.state import RuntimeState


def test_legacy_builtin_commands(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    session.messages.extend(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
    )
    state = RuntimeState()
    state.create_task("t1", "demo")
    state.memories.append("remember")
    mode = {"value": PermissionMode.DEFAULT}
    config = AgentConfig(workspace=tmp_path, model="fake")

    assert _handle_builtin(
        "/mode plan",
        session,
        store,
        {},
        {},
        {},
        {},
        config,
        RuntimeSettings(),
        state,
        mode,
    ) == "mode=plan"
    assert mode["value"] is PermissionMode.PLAN
    assert "t1" in _handle_builtin(
        "/tasks", session, store, {}, {}, {}, {}, config, RuntimeSettings(), state, mode
    )
    assert _handle_builtin(
        "/memory", session, store, {}, {}, {}, {}, config, RuntimeSettings(), state, mode
    ) == "remember"
    assert "messages=2" in _handle_builtin(
        "/diagnostics", session, store, {}, {}, {}, {}, config, RuntimeSettings(), state, mode
    )

    export_result = _handle_builtin(
        "/session-export exported.json",
        session,
        store,
        {},
        {},
        {},
        {},
        config,
        RuntimeSettings(),
        state,
        mode,
    )
    assert "exported session" in export_result
    assert (tmp_path / "exported.json").is_file()
    assert _handle_builtin(
        "/rewind 1", session, store, {}, {}, {}, {}, config, RuntimeSettings(), state, mode
    ) == "rewound 1 turn(s)"
    assert session.messages == []


def test_observability_builtin_commands(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    state = RuntimeState()
    mode = {"value": PermissionMode.AUTO}
    config = AgentConfig(workspace=tmp_path, model="fake", protocol="openai-chat")
    settings = RuntimeSettings(
        raw={
            "defaultModel": "fake",
            "models": {"fake": {"model": "fake", "protocol": "openai-chat"}},
            "hooks": {"PreToolUse": []},
        }
    )

    assert "fake" in _handle_builtin(
        "/model list", session, store, {}, {}, {}, {}, config, settings, state, mode
    )
    assert _handle_builtin(
        "/hooks", session, store, {}, {}, {}, {}, config, settings, state, mode
    ) == "PreToolUse"
    assert "mode=auto" in _handle_builtin(
        "/permissions", session, store, {}, {}, {}, {}, config, settings, state, mode
    )
    assert "messages=0" in _handle_builtin(
        "/context", session, store, {}, {}, {}, {}, config, settings, state, mode
    )
    assert "defaultModel" in _handle_builtin(
        "/config list", session, store, {}, {}, {}, {}, config, settings, state, mode
    )
    assert _handle_builtin(
        "/config get defaultModel", session, store, {}, {}, {}, {}, config, settings, state, mode
    ) == '"fake"'
    assert _handle_builtin(
        "/config set ui.theme dark", session, store, {}, {}, {}, {}, config, settings, state, mode
    ) == "set ui.theme"
    assert settings.get_path("ui.theme") == "dark"


def test_file_history_builtin_commands(tmp_path: Path) -> None:
    target = tmp_path / "note.txt"
    target.write_text("before", encoding="utf-8")
    history = FileHistory(tmp_path)
    snapshot = history.snapshot(target)
    target.write_text("after", encoding="utf-8")
    store = SessionStore(tmp_path)
    session = store.create()
    state = RuntimeState()
    mode = {"value": PermissionMode.DEFAULT}
    config = AgentConfig(workspace=tmp_path, model="fake")

    assert snapshot is not None
    assert snapshot.id in _handle_builtin(
        "/file-history list",
        session,
        store,
        {},
        {},
        {},
        {},
        config,
        RuntimeSettings(),
        state,
        mode,
    )
    assert _handle_builtin(
        f"/file-history restore {snapshot.id}",
        session,
        store,
        {},
        {},
        {},
        {},
        config,
        RuntimeSettings(),
        state,
        mode,
    ) == "restored note.txt"
    assert target.read_text(encoding="utf-8") == "before"


def test_tasks_reset_clears_persisted_task_records(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    state = RuntimeState.for_workspace(tmp_path)
    state.create_task("t1", "demo")
    mode = {"value": PermissionMode.DEFAULT}
    config = AgentConfig(workspace=tmp_path, model="fake")

    assert _handle_builtin(
        "/tasks reset",
        session,
        store,
        {},
        {},
        {},
        {},
        config,
        RuntimeSettings(),
        state,
        mode,
    ) == "tasks reset"

    assert RuntimeState.for_workspace(tmp_path).list_tasks() == ""


def test_weather_prompt_is_answered_by_weather_tool(tmp_path: Path, monkeypatch) -> None:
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
    config = AgentConfig(workspace=tmp_path, model="fake")
    state = RuntimeState()

    assert _extract_weather_location("武汉今天天气怎么样") == "武汉"
    answer = _maybe_answer_weather_prompt(
        "武汉今天天气怎么样",
        config,
        PermissionMode.AUTO,
        RuntimeSettings(),
        state,
    )

    assert answer is not None
    assert "Weather for 武汉" in answer
    assert "Temperature: 30°C" in answer
