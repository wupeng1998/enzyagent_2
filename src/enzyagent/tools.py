from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatch
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, quote, quote_plus, unquote, urlparse

import requests

from enzyagent.file_history import FileHistory
from enzyagent.hooks import HookBlocked, run_hooks
from enzyagent.mcp import McpRegistry
from enzyagent.permissions import PermissionCallback, PermissionMode, decide_permission
from enzyagent.state import RuntimeState


class ToolError(RuntimeError):
    pass


@dataclass
class LocalToolRunner:
    workspace: Path
    mode: PermissionMode = PermissionMode.DEFAULT
    ask_permission: PermissionCallback | None = None
    shell_timeout: int = 30
    runtime_state: RuntimeState | None = None
    file_history: FileHistory | None = None
    mcp_registry: McpRegistry | None = None
    hooks: dict[str, object] | None = None
    command_env: dict[str, str] | None = None
    additional_directories: list[Path] | None = None
    respect_gitignore: bool = True

    def run(self, tool_name: str, tool_input: dict[str, object]) -> str:
        decision = decide_permission(
            tool_name,
            tool_input,
            mode=self.mode,
            ask=self.ask_permission,
        )
        if not decision.allowed:
            raise ToolError(f"{tool_name} denied: {decision.reason}")

        self._run_hook("PreToolUse", tool_name, tool_input)
        try:
            result = self._run_allowed(tool_name, tool_input)
        except HookBlocked as error:
            raise ToolError(str(error)) from error
        self._run_hook("PostToolUse", tool_name, {"input": tool_input, "result": result})
        return result

    def _run_allowed(self, tool_name: str, tool_input: dict[str, object]) -> str:
        if tool_name == "read_file":
            return self._read_file(str(tool_input["path"]), int(tool_input.get("limit", 20_000)))
        if tool_name == "write_file":
            return self._write_file(str(tool_input["path"]), str(tool_input["content"]))
        if tool_name == "edit_file":
            return self._edit_file(
                str(tool_input["path"]),
                str(tool_input["old"]),
                str(tool_input["new"]),
            )
        if tool_name == "multi_edit":
            return self._multi_edit(str(tool_input["path"]), _list_of_dicts(tool_input["edits"]))
        if tool_name == "list_files":
            return self._list_files(
                str(tool_input.get("path", ".")),
                str(tool_input.get("pattern", "*")),
            )
        if tool_name == "grep":
            return self._grep(str(tool_input["pattern"]), str(tool_input.get("path", ".")))
        if tool_name == "run_shell":
            return self._run_shell(str(tool_input["command"]))
        if tool_name == "run_powershell":
            return self._run_powershell(str(tool_input["command"]))
        if tool_name == "web_fetch":
            return self._web_fetch(str(tool_input["url"]))
        if tool_name == "web_search":
            return self._web_search(str(tool_input["query"]))
        if tool_name == "weather":
            return self._weather(str(tool_input["location"]))
        if tool_name == "todo_write":
            return self._state().set_todos(_list_of_dicts(tool_input.get("items", [])))
        if tool_name == "task_create":
            return self._state().create_task(str(tool_input["id"]), str(tool_input["description"]))
        if tool_name == "task_update":
            return self._state().update_task(
                str(tool_input["id"]),
                str(tool_input["status"]),
                None if tool_input.get("result") is None else str(tool_input["result"]),
            )
        if tool_name == "task_list":
            return self._state().list_tasks()
        if tool_name == "task_get":
            task = self._state().get_task(str(tool_input["id"]))
            return f"{task.id}\t{task.status}\t{task.description}\t{task.result or ''}"
        if tool_name == "memory_write":
            return self._state().write_memory(str(tool_input["content"]))
        if tool_name == "list_mcp_resources":
            return self._mcp().list_resources()
        if tool_name == "read_mcp_resource":
            return self._mcp().read_resource(str(tool_input["uri"]))
        if tool_name == "restore_file":
            if self.file_history is None:
                raise ToolError("file history is not enabled")
            return self.file_history.restore(str(tool_input["snapshot_id"]))
        if tool_name in {"agent", "team_create", "team_delete", "send_message"}:
            return self._team_tool(tool_name, tool_input)

        raise ToolError(f"unknown tool: {tool_name}")

    def _read_file(self, path: str, limit: int = 20_000) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        return target.read_text(encoding="utf-8")[:limit]

    def _write_file(self, path: str, content: str) -> str:
        target = self._resolve(path)
        self._snapshot(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {self._display_path(target)} ({len(content)} bytes)"

    def _edit_file(self, path: str, old: str, new: str) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old)
        if occurrences != 1:
            raise ToolError(f"expected exactly one match, found {occurrences}")

        self._snapshot(target)
        target.write_text(content.replace(old, new), encoding="utf-8")
        return f"edited {self._display_path(target)}"

    def _multi_edit(self, path: str, edits: list[dict[str, object]]) -> str:
        target = self._resolve(path)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        content = target.read_text(encoding="utf-8")
        for edit in edits:
            old = str(edit["old"])
            new = str(edit["new"])
            occurrences = content.count(old)
            if occurrences != 1:
                raise ToolError(f"expected exactly one match for {old!r}, found {occurrences}")
            content = content.replace(old, new)
        self._snapshot(target)
        target.write_text(content, encoding="utf-8")
        return f"applied {len(edits)} edit(s) to {self._display_path(target)}"

    def _list_files(self, path: str = ".", pattern: str = "*") -> str:
        root = self._resolve(path)
        if not root.exists():
            raise ToolError(f"path does not exist: {path}")

        files: Iterable[Path]
        if root.is_file():
            files = [root]
        else:
            files = sorted(
                p for p in root.rglob(pattern) if p.is_file() and not self._is_ignored(p)
            )

        rel_paths = [self._display_path(p) for p in files]
        return "\n".join(rel_paths[:500])

    def _grep(self, pattern: str, path: str = ".") -> str:
        root = self._resolve(path)
        if not root.exists():
            raise ToolError(f"path does not exist: {path}")

        rg = shutil.which("rg")
        if rg:
            args = [rg, "--line-number", "--no-heading"]
            if not self.respect_gitignore:
                args.append("--no-ignore")
            args.extend([pattern, str(root)])
            completed = subprocess.run(
                args,
                cwd=self.workspace,
                capture_output=True,
                text=True,
                timeout=self.shell_timeout,
                check=False,
            )
            output = completed.stdout or completed.stderr
            return self._truncate(output)

        matches: list[str] = []
        files = [root] if root.is_file() else root.rglob("*")
        for file_path in files:
            if not file_path.is_file() or self._is_ignored(file_path):
                continue
            try:
                lines = file_path.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            for index, line in enumerate(lines, start=1):
                if pattern in line:
                    matches.append(f"{self._display_path(file_path)}:{index}:{line}")
        return self._truncate("\n".join(matches))

    def _run_shell(self, command: str) -> str:
        _reject_dangerous_shell(command)
        completed = subprocess.run(
            command,
            cwd=self.workspace,
            shell=True,
            capture_output=True,
            text=True,
            timeout=self.shell_timeout,
            env=self._command_env(),
            check=False,
        )
        parts = [f"exit_code={completed.returncode}"]
        if completed.stdout:
            parts.append("stdout:\n" + completed.stdout)
        if completed.stderr:
            parts.append("stderr:\n" + completed.stderr)
        return self._truncate("\n".join(parts))

    def _run_powershell(self, command: str) -> str:
        executable = shutil.which("pwsh") or shutil.which("powershell")
        if executable is None:
            raise ToolError("PowerShell executable was not found")
        completed = subprocess.run(
            [executable, "-NoProfile", "-Command", command],
            cwd=self.workspace,
            capture_output=True,
            text=True,
            timeout=self.shell_timeout,
            env=self._command_env(),
            check=False,
        )
        return self._truncate(
            f"exit_code={completed.returncode}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )

    def _web_fetch(self, url: str) -> str:
        try:
            response = requests.get(url, timeout=20, headers={"User-Agent": "enzyagent/0.1"})
            response.raise_for_status()
        except requests.RequestException as error:
            raise ToolError(f"web_fetch failed: {error}") from error
        return self._truncate(response.text)

    def _web_search(self, query: str) -> str:
        url = f"https://duckduckgo.com/html/?q={quote_plus(query)}"
        try:
            response = requests.get(url, timeout=20, headers={"User-Agent": "enzyagent/0.1"})
            response.raise_for_status()
        except requests.RequestException as error:
            raise ToolError(f"web_search failed: {error}") from error
        parsed = _parse_duckduckgo_results(response.text, query)
        return parsed or self._truncate(response.text)

    def _weather(self, location: str) -> str:
        url = f"https://wttr.in/{quote(location)}?format=j1"
        try:
            response = requests.get(url, timeout=20, headers={"User-Agent": "enzyagent/0.1"})
            response.raise_for_status()
            payload = response.json()
            return _format_weather(location, payload, url)
        except (requests.RequestException, json.JSONDecodeError, ToolError) as primary_error:
            fallback_url = _tianqi_url(location)
            if fallback_url is None:
                raise ToolError(f"weather failed: {primary_error}") from primary_error
            try:
                response = requests.get(
                    fallback_url,
                    timeout=20,
                    headers={"User-Agent": "Mozilla/5.0 (compatible; enzyagent/0.1)"},
                )
                response.raise_for_status()
                return _parse_tianqi_weather(location, response.text, fallback_url)
            except (requests.RequestException, ToolError) as fallback_error:
                raise ToolError(
                    f"weather failed: {primary_error}; fallback failed: {fallback_error}"
                ) from fallback_error

    def _resolve(self, path: str) -> Path:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = self.workspace / candidate
        resolved = candidate.resolve()
        allowed_roots = [self.workspace, *(self.additional_directories or [])]
        if not any(resolved == root or root in resolved.parents for root in allowed_roots):
            raise ToolError(f"path escapes workspace: {path}")
        return resolved

    def _command_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self.command_env or {})
        return env

    def _is_ignored(self, path: Path) -> bool:
        if not self.respect_gitignore:
            return False
        relative = path.relative_to(self.workspace) if self.workspace in path.parents else path
        for pattern in _gitignore_patterns(self.workspace):
            if fnmatch(relative.as_posix(), pattern) or fnmatch(path.name, pattern):
                return True
        return False

    def _display_path(self, path: Path) -> str:
        try:
            return str(path.relative_to(self.workspace))
        except ValueError:
            return str(path)

    def _state(self) -> RuntimeState:
        if self.runtime_state is None:
            self.runtime_state = RuntimeState.for_workspace(self.workspace)
        return self.runtime_state

    def _mcp(self) -> McpRegistry:
        if self.mcp_registry is None:
            self.mcp_registry = McpRegistry(self.workspace)
        return self.mcp_registry

    def _snapshot(self, target: Path) -> None:
        if self.file_history is not None:
            self.file_history.snapshot(target)

    def _run_hook(self, event: str, tool_name: str, payload: dict[str, object]) -> None:
        if self.hooks:
            run_hooks(
                self.hooks,
                event,
                {"tool_name": tool_name, **payload},
                workspace=self.workspace,
                matcher=tool_name,
            )

    def _team_tool(self, tool_name: str, tool_input: dict[str, object]) -> str:
        state = self._state()
        if tool_name == "agent":
            task_id = str(tool_input.get("name", f"agent-{len(state.tasks) + 1}"))
            return state.create_task(task_id, str(tool_input.get("prompt", "")))
        if tool_name == "team_create":
            return state.create_task(str(tool_input["team_name"]), "team session")
        if tool_name == "team_delete":
            state.clear_tasks()
            return "deleted active team"
        if tool_name == "send_message":
            state.write_memory(f"{tool_input.get('to')}: {tool_input.get('message')}")
            return "message sent"
        raise ToolError(f"unknown team tool: {tool_name}")

    @staticmethod
    def _truncate(value: str, limit: int = 20_000) -> str:
        if len(value) <= limit:
            return value
        return value[:limit] + "\n[truncated]"


def _list_of_dicts(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ToolError("expected a list of objects")
    return value


def _reject_dangerous_shell(command: str) -> None:
    dangerous = ["rm -rf /", "mkfs", ":(){", "dd if=", "> /dev/sd", "shutdown", "reboot"]
    if any(pattern in command for pattern in dangerous):
        raise ToolError(f"dangerous shell command rejected: {command}")


class _DuckDuckGoParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._current: dict[str, str] | None = None
        self._capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "a" and "result__a" in classes:
            self._current = {"title": "", "url": _decode_duckduckgo_url(attributes.get("href", ""))}
            self._capture = "title"
        elif self._current is not None and "result__snippet" in classes:
            self._capture = "snippet"

    def handle_data(self, data: str) -> None:
        if self._current is None or self._capture is None:
            return
        existing = self._current.get(self._capture, "")
        self._current[self._capture] = f"{existing} {data.strip()}".strip()

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._capture == "title":
            self._capture = None
        elif self._capture == "snippet" and tag in {"a", "div"}:
            self._capture = None
            if self._current is not None:
                self.results.append(self._current)
                self._current = None


def _parse_duckduckgo_results(html: str, query: str, *, limit: int = 5) -> str:
    parser = _DuckDuckGoParser()
    parser.feed(html)
    results = [item for item in parser.results if item.get("title")]
    if not results:
        return ""

    lines = [f"Search results for: {query}"]
    for index, item in enumerate(results[:limit], start=1):
        lines.append(f"{index}. {unescape(item.get('title', ''))}")
        if item.get("url"):
            lines.append(f"   URL: {item['url']}")
        if item.get("snippet"):
            lines.append(f"   Snippet: {unescape(item['snippet'])}")
    return "\n".join(lines)


def _format_weather(location: str, payload: object, source_url: str) -> str:
    if not isinstance(payload, dict):
        raise ToolError("weather failed: response was not a JSON object")

    current_items = payload.get("current_condition")
    if not isinstance(current_items, list) or not current_items or not isinstance(
        current_items[0], dict
    ):
        raise ToolError("weather failed: missing current weather data")
    current = current_items[0]

    forecast_items = payload.get("weather")
    forecast = (
        forecast_items[0]
        if (
            isinstance(forecast_items, list)
            and forecast_items
            and isinstance(forecast_items[0], dict)
        )
        else {}
    )
    description = _first_weather_description(current)

    lines = [
        f"Weather for {location}",
        f"Source: {source_url}",
        f"Observed: {current.get('observation_time', 'unknown')}",
        f"Condition: {description}",
        f"Temperature: {current.get('temp_C', '?')}°C",
        f"Feels like: {current.get('FeelsLikeC', '?')}°C",
        f"Humidity: {current.get('humidity', '?')}%",
        f"Precipitation: {current.get('precipMM', '?')} mm",
        (
            f"Wind: {current.get('windspeedKmph', '?')} km/h "
            f"{current.get('winddir16Point', '')}"
        ).strip(),
    ]
    if forecast:
        lines.append(
            f"Today: {forecast.get('mintempC', '?')}°C to {forecast.get('maxtempC', '?')}°C"
        )
    return "\n".join(lines)


def _tianqi_url(location: str) -> str | None:
    slugs = {
        "武汉": "wuhan",
        "wuhan": "wuhan",
    }
    slug = slugs.get(location.strip().lower()) or slugs.get(location.strip())
    if slug is None:
        return None
    return f"https://www.tianqi.com/{slug}/today/"


def _parse_tianqi_weather(location: str, html: str, source_url: str) -> str:
    current = re.search(
        r'<p class="now">\s*<b>(?P<temp>[^<]+)</b>\s*<i>(?P<unit>[^<]+)</i>',
        html,
    )
    condition = re.search(
        r"<span>\s*<b>(?P<condition>[^<]+)</b>\s*(?P<range>[^<]+℃)\s*</span>",
        html,
    )
    details_match = re.search(r'<dd class="shidu">(?P<details>.*?)</dd>', html, re.S)
    if current is None and condition is None and details_match is None:
        raise ToolError("weather failed: missing tianqi weather data")

    lines = [f"Weather for {location}", f"Source: {source_url}"]
    if condition is not None:
        lines.append(f"Condition: {unescape(condition.group('condition')).strip()}")
    if current is not None:
        lines.append(
            f"Temperature: {current.group('temp').strip()}{unescape(current.group('unit')).strip()}"
        )
    if condition is not None:
        lines.append(f"Today: {unescape(condition.group('range')).strip()}")
    if details_match is not None:
        details = re.findall(r"<b>(.*?)</b>", details_match.group("details"), re.S)
        for detail in details:
            text = _strip_html(detail)
            if text:
                lines.append(text)
    return "\n".join(lines)


def _strip_html(value: str) -> str:
    return unescape(re.sub(r"<[^>]+>", "", value)).strip()


def _first_weather_description(current: dict[object, object]) -> str:
    descriptions = current.get("weatherDesc")
    if isinstance(descriptions, list) and descriptions and isinstance(descriptions[0], dict):
        value = descriptions[0].get("value")
        if value:
            return str(value).strip()
    return "unknown"


def _decode_duckduckgo_url(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = f"https:{href}"
    parsed = urlparse(href)
    target = parse_qs(parsed.query).get("uddg")
    if target:
        return unquote(target[0])
    return href


def _gitignore_patterns(workspace: Path) -> list[str]:
    path = workspace / ".gitignore"
    if not path.is_file():
        return []
    patterns: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("!"):
            continue
        patterns.append(stripped.rstrip("/"))
        if "/" not in stripped:
            patterns.append(f"**/{stripped.rstrip('/')}")
    return patterns
