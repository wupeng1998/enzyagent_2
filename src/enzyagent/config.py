from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentConfig:
    workspace: Path
    model: str
    protocol: str = "openai-chat"
    base_url: str | None = None
    api_key: str | None = None
    max_steps: int = 20
    shell_timeout: int = 30


def load_config(
    *,
    workspace: str | None = None,
    model: str | None = None,
    protocol: str = "openai-chat",
    base_url: str | None = None,
    api_key: str | None = None,
    max_steps: int = 20,
    shell_timeout: int = 30,
) -> AgentConfig:
    model_name = model or os.getenv("ENZYAGENT_MODEL") or os.getenv("OLLAMA_MODEL")
    if not model_name:
        raise ValueError("Set --model, ENZYAGENT_MODEL, or OLLAMA_MODEL before running the agent.")

    workspace_path = Path(workspace or os.getcwd()).resolve()
    ollama_base_url = _ollama_base_url() if model_name == os.getenv("OLLAMA_MODEL") else None
    return AgentConfig(
        workspace=workspace_path,
        model=model_name,
        protocol=protocol,
        base_url=base_url or os.getenv("OPENAI_BASE_URL") or ollama_base_url,
        api_key=api_key or os.getenv("OPENAI_API_KEY"),
        max_steps=max_steps,
        shell_timeout=shell_timeout,
    )


def _ollama_base_url() -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    if base_url.endswith("/v1"):
        return base_url
    return f"{base_url}/v1"
