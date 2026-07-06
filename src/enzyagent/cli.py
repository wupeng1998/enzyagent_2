from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from rich.console import Console

from enzyagent import __version__
from enzyagent.agent import SYSTEM_PROMPT, run_agent, run_agent_stream
from enzyagent.config import load_config
from enzyagent.context import load_project_context
from enzyagent.extensions import (
    Extension,
    load_agents,
    load_commands,
    load_output_styles,
    load_skills,
    render_command,
)
from enzyagent.file_history import FileHistory
from enzyagent.hooks import HookBlocked, run_hooks
from enzyagent.mcp import McpRegistry
from enzyagent.permissions import PermissionMode
from enzyagent.session import Session, SessionStore
from enzyagent.settings import RuntimeSettings, load_settings
from enzyagent.state import RuntimeState
from enzyagent.tools import LocalToolRunner, ToolError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="enzyagent",
        description="Pure Python LangGraph coding agent.",
    )
    parser.add_argument("-v", "--version", action="store_true", help="print version and exit")
    parser.add_argument(
        "-p",
        "--print",
        dest="print_prompt",
        nargs="?",
        help="run one prompt and exit",
    )
    parser.add_argument("--output-format", choices=["text", "json", "stream-json"], default="text")
    parser.add_argument("--model", help="model profile id or raw model name")
    parser.add_argument("--base-url", help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", help="model API key")
    parser.add_argument("--workspace", help="workspace path; defaults to current directory")
    parser.add_argument("--settings", help="extra settings.json path")
    parser.add_argument("--image", action="append", default=[], help="attach an image path")
    parser.add_argument("--max-steps", type=int, default=20, help="maximum tool loop steps")
    parser.add_argument(
        "--shell-timeout",
        type=int,
        default=30,
        help="shell command timeout in seconds",
    )
    parser.add_argument(
        "--permission-mode",
        choices=[item.value for item in PermissionMode],
        default=PermissionMode.DEFAULT.value,
        help="default asks in interactive mode, plan denies mutations, auto approves mutations",
    )
    parser.add_argument("--plan", action="store_true", help="shortcut for --permission-mode plan")
    parser.add_argument("--auto", action="store_true", help="shortcut for --permission-mode auto")
    parser.add_argument("--resume", nargs="?", const="", help="resume latest or a specific session")
    parser.add_argument(
        "--dump-system-prompt",
        action="store_true",
        help="print system prompt and exit",
    )
    parser.add_argument("--agent-teams", action="store_true", help="enable agent-team tool surface")
    return parser


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = build_parser().parse_args(argv)

    if args.version:
        print(f"enzyagent v{__version__}")
        return

    workspace = Path(args.workspace or Path.cwd()).resolve()
    settings = load_settings(
        workspace,
        Path(args.settings).resolve() if args.settings else None,
    )
    if args.dump_system_prompt:
        print(SYSTEM_PROMPT)
        return

    mode = _mode_from_args(args)
    config = _config_from_args(args, settings, workspace)
    runtime_state = RuntimeState.for_workspace(workspace)
    session_store = SessionStore(workspace)
    session = _load_session(args.resume, session_store)
    images = [Path(path).resolve() for path in args.image]
    project_context = load_project_context(workspace)
    _run_lifecycle_hooks(
        settings,
        "SessionStart",
        {"session_id": session.id, "workspace": str(workspace)},
        workspace,
        matcher="resume" if args.resume is not None else "startup",
    )

    if args.print_prompt is not None:
        prompt = args.print_prompt or sys.stdin.read().strip()
        _run_headless(
            prompt,
            args.output_format,
            config,
            mode,
            settings,
            runtime_state,
            session,
            session_store,
            images,
            project_context,
        )
        return

    _run_repl(config, mode, settings, runtime_state, session, session_store, project_context)


def _config_from_args(args: argparse.Namespace, settings: RuntimeSettings, workspace: Path):
    model_name = args.model or settings.default_model
    if not model_name:
        raise SystemExit(
            "Set --model, ENZYAGENT_MODEL, OLLAMA_MODEL, or defaultModel in settings.json."
        )
    profile = settings.model_profile(model_name)
    return load_config(
        workspace=str(workspace),
        model=profile.model,
        protocol=profile.protocol,
        base_url=args.base_url or profile.base_url,
        api_key=args.api_key or profile.api_key,
        max_steps=args.max_steps,
        shell_timeout=args.shell_timeout,
    )


def _load_session(resume_arg: str | None, store: SessionStore) -> Session:
    if resume_arg is None:
        return store.create()
    return store.load(resume_arg or None)


def _run_headless(
    prompt: str,
    output_format: str,
    config,
    mode: PermissionMode,
    settings: RuntimeSettings,
    runtime_state: RuntimeState,
    session: Session,
    session_store: SessionStore,
    images: list[Path],
    project_context: str,
) -> None:
    styles = load_output_styles(config.workspace)
    prompt = _apply_output_style(prompt, settings.output_style, styles)
    _run_lifecycle_hooks(
        settings,
        "UserPromptSubmit",
        {"session_id": session.id, "prompt": prompt},
        config.workspace,
    )
    weather_answer = _maybe_answer_weather_prompt(prompt, config, mode, settings, runtime_state)
    if weather_answer is not None:
        _append_session(session, prompt, weather_answer)
        session_store.save(session)
        _run_lifecycle_hooks(
            settings,
            "Stop",
            {"session_id": session.id, "last_assistant_message": weather_answer},
            config.workspace,
        )
        if output_format == "json":
            print(json.dumps({"text": weather_answer, "steps": 1, "session_id": session.id}))
        elif output_format == "stream-json":
            print(json.dumps({"type": "assistant", "text": weather_answer}, ensure_ascii=False))
            print(json.dumps({"type": "result", "steps": 1}, ensure_ascii=False))
        else:
            print(weather_answer)
        return

    if output_format == "stream-json":
        events = run_agent_stream(
            prompt,
            config,
            mode=mode,
            runtime_state=runtime_state,
            hooks=settings.hooks,
            project_context=project_context,
            command_env=settings.env,
            additional_directories=settings.additional_directories,
            respect_gitignore=settings.respect_gitignore,
        )
        for event in events:
            print(json.dumps(event, ensure_ascii=False))
        _run_lifecycle_hooks(
            settings,
            "Stop",
            {"session_id": session.id, "last_assistant_message": events[-2].get("text", "")},
            config.workspace,
        )
        return

    result = run_agent(
        prompt,
        config,
        mode=mode,
        runtime_state=runtime_state,
        hooks=settings.hooks,
        images=images,
        prior_messages=_messages_from_session(session),
        command_env=settings.env,
        additional_directories=settings.additional_directories,
        respect_gitignore=settings.respect_gitignore,
        project_context=project_context,
    )
    _append_session(session, prompt, result.text)
    session_store.save(session)
    _run_lifecycle_hooks(
        settings,
        "Stop",
        {"session_id": session.id, "last_assistant_message": result.text},
        config.workspace,
    )

    if output_format == "json":
        print(json.dumps({"text": result.text, "steps": result.steps, "session_id": session.id}))
    else:
        print(result.text)


def _run_repl(
    config,
    mode: PermissionMode,
    settings: RuntimeSettings,
    runtime_state: RuntimeState,
    session: Session,
    session_store: SessionStore,
    project_context: str,
) -> None:
    console = Console()
    skills = load_skills(config.workspace)
    commands = load_commands(config.workspace)
    agents = load_agents(config.workspace)
    styles = load_output_styles(config.workspace)
    current_mode = {"value": mode}
    console.print("[bold]EnzyAgent[/bold]. Type /help or /exit.")

    while True:
        try:
            prompt = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if not prompt:
            continue
        if prompt in {"/exit", "/quit", "/bye"}:
            session_store.save(session)
            _run_lifecycle_hooks(
                settings,
                "Stop",
                {"session_id": session.id, "last_assistant_message": ""},
                config.workspace,
            )
            return
        handled = _handle_builtin(
            prompt,
            session,
            session_store,
            skills,
            commands,
            agents,
            styles,
            config,
            settings,
            runtime_state,
            current_mode,
        )
        if handled is not None:
            console.print(handled)
            continue

        prompt = _expand_slash_prompt(prompt, skills, commands)
        prompt = _apply_output_style(prompt, settings.output_style, styles)
        _run_lifecycle_hooks(
            settings,
            "UserPromptSubmit",
            {"session_id": session.id, "prompt": prompt},
            config.workspace,
        )
        weather_answer = _maybe_answer_weather_prompt(
            prompt,
            config,
            current_mode["value"],
            settings,
            runtime_state,
        )
        if weather_answer is not None:
            _append_session(session, prompt, weather_answer)
            session_store.save(session)
            _run_lifecycle_hooks(
                settings,
                "Stop",
                {"session_id": session.id, "last_assistant_message": weather_answer},
                config.workspace,
            )
            console.print(weather_answer)
            continue

        result = run_agent(
            prompt,
            config,
            mode=current_mode["value"],
            ask_permission=_ask_permission,
            runtime_state=runtime_state,
            hooks=settings.hooks,
            prior_messages=_messages_from_session(session),
            command_env=settings.env,
            additional_directories=settings.additional_directories,
            respect_gitignore=settings.respect_gitignore,
            project_context=project_context,
        )
        _append_session(session, prompt, result.text)
        session_store.save(session)
        _run_lifecycle_hooks(
            settings,
            "Stop",
            {"session_id": session.id, "last_assistant_message": result.text},
            config.workspace,
        )
        console.print(result.text)


def _handle_builtin(
    prompt: str,
    session: Session,
    session_store: SessionStore,
    skills: dict[str, Extension],
    commands: dict[str, Extension],
    agents: dict[str, Extension],
    styles: dict[str, Extension],
    config,
    settings: RuntimeSettings,
    runtime_state: RuntimeState,
    current_mode: dict[str, PermissionMode],
) -> str | None:
    if prompt == "/help":
        return (
            "/help /clear /compact /history /skills /agents /commands /output-style "
            "/mcp /config /mode /tasks /memory /session-export /rewind "
            "/model /hooks /permissions /diff /context /file-history /diagnostics /exit "
            "plus skill and command slash prompts"
        )
    if prompt == "/clear":
        session.messages.clear()
        return "conversation cleared"
    if prompt == "/compact":
        if len(session.messages) > 40:
            session.messages = session.messages[-40:]
        return f"context compacted to {len(session.messages)} message(s)"
    if prompt == "/history":
        return "\n".join(session_store.list())
    if prompt.startswith("/model"):
        parts = prompt.split()
        if len(parts) == 2 and parts[1] == "list":
            names = settings.model_names
            return "\n".join(names) if names else config.model
        return f"model={config.model}\nprotocol={config.protocol}"
    if prompt == "/mode" or prompt.startswith("/mode "):
        parts = prompt.split()
        if len(parts) == 2:
            current_mode["value"] = PermissionMode(parts[1])
            return f"mode={current_mode['value'].value}"
        return f"mode={current_mode['value'].value}"
    if prompt.startswith("/tasks"):
        parts = prompt.split()
        if len(parts) == 2 and parts[1] == "reset":
            runtime_state.clear_tasks()
            runtime_state.todos.clear()
            return "tasks reset"
        return runtime_state.list_tasks()
    if prompt == "/memory":
        return "\n".join(runtime_state.memories)
    if prompt.startswith("/session-export"):
        parts = prompt.split(maxsplit=1)
        target = Path(parts[1]) if len(parts) == 2 else config.workspace / f"{session.id}.json"
        target = target if target.is_absolute() else config.workspace / target
        target.write_text(
            json.dumps(session.messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return f"exported session to {target}"
    if prompt.startswith("/rewind"):
        parts = prompt.split()
        count = int(parts[1]) if len(parts) == 2 else 1
        del session.messages[-2 * count :]
        return f"rewound {count} turn(s)"
    if prompt == "/diagnostics":
        return (
            f"workspace={config.workspace}\n"
            f"model={config.model}\n"
            f"protocol={config.protocol}\n"
            f"mode={current_mode['value'].value}\n"
            f"session={session.id}\n"
            f"messages={len(session.messages)}\n"
            f"respectGitignore={settings.respect_gitignore}\n"
            f"additionalDirectories={len(settings.additional_directories)}"
        )
    if prompt == "/hooks":
        if not settings.hooks:
            return ""
        return "\n".join(sorted(settings.hooks))
    if prompt == "/permissions":
        return (
            f"mode={current_mode['value'].value}\n"
            "read_only=read_file,list_files,grep,web_fetch,web_search,"
            "weather,task_list,task_get,list_mcp_resources,read_mcp_resource\n"
            "mutating=write_file,edit_file,multi_edit,run_shell,run_powershell,"
            "todo_write,task_create,task_update,memory_write,restore_file,"
            "agent,team_create,team_delete,send_message"
        )
    if prompt.startswith("/diff"):
        parts = prompt.split(maxsplit=1)
        target = parts[1] if len(parts) == 2 else "--"
        return _git_diff(config.workspace, target)
    if prompt.startswith("/file-history"):
        return _handle_file_history_command(prompt, config.workspace)
    if prompt == "/context":
        return f"messages={len(session.messages)}\ncompact_after=40"
    if prompt == "/skills":
        return "\n".join(sorted(skills))
    if prompt == "/agents":
        return "\n".join(sorted(agents))
    if prompt == "/commands":
        return "\n".join(sorted(commands))
    if prompt.startswith("/output-style"):
        return "\n".join(sorted(styles))
    if prompt.startswith("/mcp"):
        return McpRegistry(config.workspace).list_resources()
    if prompt.startswith("/config"):
        return _handle_config_command(prompt, config, settings)
    return None


def _maybe_answer_weather_prompt(
    prompt: str,
    config,
    mode: PermissionMode,
    settings: RuntimeSettings,
    runtime_state: RuntimeState,
) -> str | None:
    location = _extract_weather_location(prompt)
    if location is None:
        return None

    runner = LocalToolRunner(
        config.workspace,
        mode=mode,
        runtime_state=runtime_state,
        hooks=settings.hooks,
        command_env=settings.env,
        additional_directories=settings.additional_directories,
        respect_gitignore=settings.respect_gitignore,
    )
    try:
        return runner.run("weather", {"location": location})
    except ToolError as error:
        return f"weather lookup failed: {error}"


def _extract_weather_location(prompt: str) -> str | None:
    text = prompt.strip()
    if "天气" in text and any(marker in text for marker in ("今天", "现在", "怎么样", "预报")):
        before_weather = text.split("天气", maxsplit=1)[0]
        for token in ("今天", "现在", "当前", "请问", "帮我查", "查一下", "搜索", "联网"):
            before_weather = before_weather.replace(token, "")
        location = before_weather.strip(" ，。！？?：:,.!\"'")
        return location or None

    lowered = text.lower()
    if "weather in " in lowered:
        location = text[lowered.index("weather in ") + len("weather in ") :].strip(
            " ，。！？?：:,.!\"'"
        )
        return location or None

    return None


def _handle_config_command(prompt: str, config, settings: RuntimeSettings) -> str:
    parts = prompt.split(maxsplit=3)
    if len(parts) == 1 or (len(parts) == 2 and parts[1] == "list"):
        return json.dumps(settings.raw, ensure_ascii=False, indent=2, sort_keys=True)
    if len(parts) == 3 and parts[1] == "get":
        return json.dumps(settings.get_path(parts[2]), ensure_ascii=False)
    if len(parts) == 4 and parts[1] == "set":
        settings.set_path(parts[2], _parse_config_value(parts[3]))
        return f"set {parts[2]}"
    return f"workspace={config.workspace}\nmodel={config.model}\nprotocol={config.protocol}"


def _parse_config_value(value: str) -> object:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _git_diff(workspace: Path, target: str) -> str:
    args = ["git", "diff"]
    if target != "--":
        args.extend(["--", target])
    completed = subprocess.run(
        args,
        cwd=workspace,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout or completed.stderr


def _handle_file_history_command(prompt: str, workspace: Path) -> str:
    history = FileHistory(workspace)
    parts = prompt.split()
    if len(parts) == 1 or (len(parts) == 2 and parts[1] == "list"):
        return history.render_list()
    if len(parts) == 3 and parts[1] == "restore":
        return history.restore(parts[2])
    return "usage: /file-history [list|restore <snapshot-id>]"


def _run_lifecycle_hooks(
    settings: RuntimeSettings,
    event: str,
    payload: dict[str, object],
    workspace: Path,
    *,
    matcher: str = "*",
) -> None:
    try:
        run_hooks(settings.hooks, event, payload, workspace=workspace, matcher=matcher)
    except HookBlocked as error:
        raise SystemExit(str(error)) from error


def _expand_slash_prompt(
    prompt: str,
    skills: dict[str, Extension],
    commands: dict[str, Extension],
) -> str:
    if not prompt.startswith("/"):
        return prompt
    name, _, arguments = prompt[1:].partition(" ")
    if name in skills:
        return render_command(skills[name], arguments)
    if name in commands:
        return render_command(commands[name], arguments)
    return prompt


def _apply_output_style(
    prompt: str,
    style_name: str | None,
    styles: dict[str, Extension],
) -> str:
    if not style_name or style_name not in styles or not styles[style_name].body.strip():
        return prompt
    return f"{styles[style_name].body.strip()}\n\n{prompt}"


def _messages_from_session(session: Session) -> list[BaseMessage]:
    from langchain_core.messages import AIMessage, HumanMessage

    messages: list[BaseMessage] = []
    for item in session.messages:
        if item.get("role") == "user":
            messages.append(HumanMessage(content=str(item.get("content", ""))))
        elif item.get("role") == "assistant":
            messages.append(AIMessage(content=str(item.get("content", ""))))
    return messages


def _append_session(session: Session, user_prompt: str, assistant_text: str) -> None:
    session.messages.append({"role": "user", "content": user_prompt})
    session.messages.append({"role": "assistant", "content": assistant_text})


def _mode_from_args(args: argparse.Namespace) -> PermissionMode:
    if args.plan:
        return PermissionMode.PLAN
    if args.auto:
        return PermissionMode.AUTO
    return PermissionMode(args.permission_mode)


def _ask_permission(tool_name: str, tool_input: dict[str, object]) -> bool:
    print(f"\nTool request: {tool_name}({tool_input})")
    answer = input("Allow? [y/N] ").strip().lower()
    return answer in {"y", "yes"}
