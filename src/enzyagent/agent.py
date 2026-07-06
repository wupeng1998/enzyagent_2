from __future__ import annotations

import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Protocol, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from enzyagent.config import AgentConfig
from enzyagent.file_history import FileHistory
from enzyagent.mcp import McpRegistry
from enzyagent.multimodal import image_content_block
from enzyagent.permissions import PermissionCallback, PermissionMode
from enzyagent.state import RuntimeState
from enzyagent.tools import LocalToolRunner, ToolError


class ChatModel(Protocol):
    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        ...


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    steps: int


@dataclass
class AgentResult:
    text: str
    messages: list[BaseMessage]
    steps: int


SYSTEM_PROMPT = """You are EnzyAgent, a terminal coding assistant.
Use tools when you need current workspace evidence. Prefer small, direct edits.
For current weather questions, call the weather tool with the requested location.
When a web result suggests a source URL, fetch it yourself before giving up.
Never invent file contents, command results, or paths. Explain briefly when done."""


def build_langchain_model(config: AgentConfig) -> ChatModel:
    kwargs: dict[str, Any] = {"model": config.model, "temperature": 0}
    if config.protocol == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if config.base_url:
            kwargs["base_url"] = config.base_url
        if config.api_key:
            kwargs["api_key"] = config.api_key
        return ChatAnthropic(**kwargs)
    if config.protocol == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if config.api_key:
            kwargs["google_api_key"] = config.api_key
        return ChatGoogleGenerativeAI(**kwargs)
    if config.base_url:
        kwargs["base_url"] = config.base_url
        kwargs["api_key"] = config.api_key or "not-needed"
    elif config.api_key:
        kwargs["api_key"] = config.api_key
    return ChatOpenAI(**kwargs)


def build_agent_tools(runner: LocalToolRunner) -> list[Any]:
    @tool
    def read_file(path: str, limit: int = 20_000) -> str:
        """Read a UTF-8 text file inside the workspace."""
        return runner.run("read_file", {"path": path, "limit": limit})

    @tool
    def write_file(path: str, content: str) -> str:
        """Write a UTF-8 text file inside the workspace."""
        return runner.run("write_file", {"path": path, "content": content})

    @tool
    def edit_file(path: str, old: str, new: str) -> str:
        """Replace exactly one text occurrence in a UTF-8 file."""
        return runner.run("edit_file", {"path": path, "old": old, "new": new})

    @tool
    def multi_edit(path: str, edits: list[dict[str, str]]) -> str:
        """Apply multiple exact text replacements to one UTF-8 file."""
        return runner.run("multi_edit", {"path": path, "edits": edits})

    @tool
    def list_files(path: str = ".", pattern: str = "*") -> str:
        """List files inside the workspace."""
        return runner.run("list_files", {"path": path, "pattern": pattern})

    @tool
    def grep(pattern: str, path: str = ".") -> str:
        """Search text inside workspace files."""
        return runner.run("grep", {"pattern": pattern, "path": path})

    @tool
    def run_shell(command: str) -> str:
        """Run a shell command in the workspace."""
        return runner.run("run_shell", {"command": command})

    @tool
    def run_powershell(command: str) -> str:
        """Run a PowerShell command in the workspace when PowerShell is installed."""
        return runner.run("run_powershell", {"command": command})

    @tool
    def web_fetch(url: str) -> str:
        """Fetch a web page by URL."""
        return runner.run("web_fetch", {"url": url})

    @tool
    def web_search(query: str) -> str:
        """Search the web and return readable result titles, URLs, and snippets."""
        return runner.run("web_search", {"query": query})

    @tool
    def weather(location: str) -> str:
        """Get current weather for a city or location from an online weather service."""
        return runner.run("weather", {"location": location})

    @tool
    def todo_write(items: list[dict[str, str]]) -> str:
        """Replace the session todo list."""
        return runner.run("todo_write", {"items": items})

    @tool
    def task_create(id: str, description: str) -> str:
        """Create a background task record."""
        return runner.run("task_create", {"id": id, "description": description})

    @tool
    def task_update(id: str, status: str, result: str | None = None) -> str:
        """Update a background task record."""
        return runner.run("task_update", {"id": id, "status": status, "result": result})

    @tool
    def task_list() -> str:
        """List background task records."""
        return runner.run("task_list", {})

    @tool
    def task_get(id: str) -> str:
        """Get one background task record."""
        return runner.run("task_get", {"id": id})

    @tool
    def memory_write(content: str) -> str:
        """Store a project memory in the current runtime state."""
        return runner.run("memory_write", {"content": content})

    @tool
    def list_mcp_resources() -> str:
        """List configured MCP resources and servers."""
        return runner.run("list_mcp_resources", {})

    @tool
    def read_mcp_resource(uri: str) -> str:
        """Read a simple MCP resource URI."""
        return runner.run("read_mcp_resource", {"uri": uri})

    @tool
    def agent(name: str, prompt: str) -> str:
        """Create a sub-agent task record."""
        return runner.run("agent", {"name": name, "prompt": prompt})

    @tool
    def team_create(team_name: str) -> str:
        """Create an agent team task record."""
        return runner.run("team_create", {"team_name": team_name})

    @tool
    def send_message(to: str, message: str) -> str:
        """Send a message to a named teammate mailbox."""
        return runner.run("send_message", {"to": to, "message": message})

    @tool
    def team_delete() -> str:
        """Delete the active team task records."""
        return runner.run("team_delete", {})

    return [
        read_file,
        write_file,
        edit_file,
        multi_edit,
        list_files,
        grep,
        run_shell,
        run_powershell,
        web_fetch,
        web_search,
        weather,
        todo_write,
        task_create,
        task_update,
        task_list,
        task_get,
        memory_write,
        list_mcp_resources,
        read_mcp_resource,
        agent,
        team_create,
        send_message,
        team_delete,
    ]


def create_agent_graph(model: ChatModel, tools: list[Any], *, max_steps: int) -> CompiledStateGraph:
    tools_by_name = {item.name: item for item in tools}
    model_with_tools = model.bind_tools(tools) if hasattr(model, "bind_tools") else model

    def call_model(state: AgentState) -> dict[str, list[BaseMessage]]:
        response = model_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    def run_tools(state: AgentState) -> dict[str, object]:
        last = state["messages"][-1]
        tool_messages: list[ToolMessage] = []
        for call in getattr(last, "tool_calls", []) or []:
            selected_tool = tools_by_name.get(call["name"])
            if selected_tool is None:
                content = f"ToolError: unknown tool {call['name']}"
            else:
                try:
                    content = selected_tool.invoke(call["args"])
                except ToolError as error:
                    content = f"ToolError: {error}"
            tool_messages.append(ToolMessage(content=str(content), tool_call_id=call["id"]))
        return {"messages": tool_messages, "steps": state["steps"] + 1}

    def route(state: AgentState) -> str:
        if state["steps"] >= max_steps:
            return END
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def run_agent(
    prompt: str,
    config: AgentConfig,
    *,
    mode: PermissionMode = PermissionMode.DEFAULT,
    ask_permission: PermissionCallback | None = None,
    model: ChatModel | None = None,
    runtime_state: RuntimeState | None = None,
    hooks: dict[str, object] | None = None,
    images: list[Path] | None = None,
    prior_messages: list[BaseMessage] | None = None,
    command_env: dict[str, str] | None = None,
    additional_directories: list[Path] | None = None,
    respect_gitignore: bool = True,
    project_context: str | None = None,
) -> AgentResult:
    runtime_state = runtime_state or RuntimeState.for_workspace(config.workspace)
    runner = LocalToolRunner(
        workspace=config.workspace,
        mode=mode,
        ask_permission=ask_permission,
        shell_timeout=config.shell_timeout,
        runtime_state=runtime_state,
        file_history=FileHistory(config.workspace),
        mcp_registry=McpRegistry(config.workspace),
        hooks=hooks,
        command_env=command_env,
        additional_directories=additional_directories,
        respect_gitignore=respect_gitignore,
    )
    tools = build_agent_tools(runner)
    chat_model = model or build_langchain_model(config)
    graph = create_agent_graph(chat_model, tools, max_steps=config.max_steps)
    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    if project_context:
        messages.append(SystemMessage(content=project_context))
    if prior_messages:
        messages.extend(_compact_messages(prior_messages))
    messages.append(_build_user_message(prompt, images or []))
    initial_state = {
        "messages": messages,
        "steps": 0,
    }
    final_state = graph.invoke(
        initial_state,
        config={"recursion_limit": max(10, config.max_steps * 3)},
    )
    messages = final_state["messages"]
    text = _last_assistant_text(messages)
    if not text:
        text = f"Stopped after {final_state['steps']} tool step(s) without a final answer."
    return AgentResult(text=text, messages=messages, steps=final_state["steps"])


def run_agent_stream(
    prompt: str,
    config: AgentConfig,
    *,
    mode: PermissionMode = PermissionMode.DEFAULT,
    model: ChatModel | None = None,
    runtime_state: RuntimeState | None = None,
    hooks: dict[str, object] | None = None,
    project_context: str | None = None,
    command_env: dict[str, str] | None = None,
    additional_directories: list[Path] | None = None,
    respect_gitignore: bool = True,
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = [{"type": "system", "event": "init", "model": config.model}]
    result = run_agent(
        prompt,
        config,
        mode=mode,
        model=model,
        runtime_state=runtime_state,
        hooks=hooks,
        project_context=project_context,
        command_env=command_env,
        additional_directories=additional_directories,
        respect_gitignore=respect_gitignore,
    )
    events.append({"type": "assistant", "text": result.text})
    events.append({"type": "result", "steps": result.steps})
    return events


def _last_assistant_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and message.content:
            return str(message.content)
    return ""


def _build_user_message(prompt: str, images: list[Path]) -> HumanMessage:
    if not images:
        return HumanMessage(content=prompt)
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(image_content_block(path) for path in images)
    return HumanMessage(content=content)


def _compact_messages(messages: list[BaseMessage], keep_last: int = 40) -> list[BaseMessage]:
    if len(messages) <= keep_last:
        return messages
    summary = SystemMessage(
        content=f"Earlier context compacted: {len(messages) - keep_last} message(s)."
    )
    return [summary, *messages[-keep_last:]]
