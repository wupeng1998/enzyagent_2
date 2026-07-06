from pathlib import Path

from enzyagent.config import load_config
from enzyagent.extensions import (
    load_agents,
    load_commands,
    load_output_styles,
    load_skills,
    render_command,
)
from enzyagent.session import SessionStore
from enzyagent.settings import load_settings


def test_settings_model_profile_expands_project_settings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    config_dir = tmp_path / ".easy-agent"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(
        """
        {
          "defaultModel": "gpt",
          "models": {
            "gpt": {
              "protocol": "openai-chat",
              "model": "gpt-4o-mini",
              "apiKey": "${OPENAI_API_KEY}"
            }
          }
        }
        """,
        encoding="utf-8",
    )

    settings = load_settings(tmp_path)
    profile = settings.model_profile("gpt")

    assert settings.default_model == "gpt"
    assert profile.model == "gpt-4o-mini"
    assert profile.api_key == "secret"
    assert settings.model_names == ["gpt"]
    assert settings.get_path("models.gpt.model") == "gpt-4o-mini"
    settings.set_path("models.gpt.temperature", 0)
    assert settings.get_path("models.gpt.temperature") == 0
    assert settings.env == {}
    assert settings.additional_directories == []
    assert settings.respect_gitignore is True


def test_ollama_environment_is_default_model(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:35b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    settings = load_settings(tmp_path)
    profile = settings.model_profile(settings.default_model or "")
    config = load_config(workspace=str(tmp_path))

    assert settings.default_model == "qwen3.5:35b"
    assert profile.protocol == "openai-chat"
    assert profile.model == "qwen3.5:35b"
    assert profile.base_url == "http://localhost:11434/v1"
    assert config.model == "qwen3.5:35b"
    assert config.base_url == "http://localhost:11434/v1"


def test_runtime_settings_legacy_keys(tmp_path: Path) -> None:
    extra = tmp_path / "extra"
    config_dir = tmp_path / ".easy-agent"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(
        json_text := f"""
        {{
          "env": {{"DEMO_FLAG": "enabled"}},
          "additionalDirectories": ["{extra}"],
          "respectGitignore": false
        }}
        """,
        encoding="utf-8",
    )

    settings = load_settings(tmp_path)

    assert "DEMO_FLAG" in json_text
    assert settings.env == {"DEMO_FLAG": "enabled"}
    assert settings.additional_directories == [extra.resolve()]
    assert settings.respect_gitignore is False


def test_extensions_load_project_markdown(tmp_path: Path) -> None:
    skill_dir = tmp_path / ".easy-agent" / "skills"
    command_dir = tmp_path / ".easy-agent" / "commands"
    skill_dir.mkdir(parents=True)
    command_dir.mkdir(parents=True)
    (skill_dir / "review.md").write_text(
        "---\ndescription: Review\n---\nReview $ARGUMENTS",
        encoding="utf-8",
    )
    (command_dir / "say.md").write_text("Say $1 to $2", encoding="utf-8")

    skills = load_skills(tmp_path)
    commands = load_commands(tmp_path)

    assert render_command(skills["review"], "src") == "Review src"
    assert render_command(commands["say"], "hello world") == "Say hello to world"
    assert "general-purpose" in load_agents(tmp_path)
    assert "default" in load_output_styles(tmp_path)


def test_session_store_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    session = store.create()
    session.messages.append({"role": "user", "content": "hi"})

    store.save(session)
    loaded = store.load(session.id)

    assert loaded.id == session.id
    assert loaded.messages == [{"role": "user", "content": "hi"}]
