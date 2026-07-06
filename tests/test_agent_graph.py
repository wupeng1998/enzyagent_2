from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage

from enzyagent.agent import run_agent
from enzyagent.config import AgentConfig
from enzyagent.permissions import PermissionMode


class FakeModel:
    def __init__(self) -> None:
        self.calls = 0
        self.seen_messages: list[BaseMessage] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.seen_messages = messages
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "read_file",
                        "args": {"path": "README.md"},
                    }
                ],
            )
        return AIMessage(content="The README was read.")


def test_graph_runs_tool_then_returns_final_answer(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    config = AgentConfig(workspace=tmp_path, model="fake", max_steps=3)

    result = run_agent(
        "inspect README",
        config,
        mode=PermissionMode.AUTO,
        model=FakeModel(),
    )

    assert result.text == "The README was read."
    assert result.steps == 1


def test_project_context_is_injected(tmp_path: Path) -> None:
    config = AgentConfig(workspace=tmp_path, model="fake", max_steps=1)
    model = FakeModel()

    result = run_agent(
        "hello",
        config,
        mode=PermissionMode.AUTO,
        model=model,
        project_context="Project rule: keep it tidy.",
    )

    assert result.text == "The README was read."
    assert any("Project rule" in str(message.content) for message in model.seen_messages)
