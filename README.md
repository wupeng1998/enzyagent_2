# EnzyAgent

EnzyAgent is the pure Python rewrite of Easy Agent. It keeps the Easy Agent
coding-agent feature surface while replacing the TypeScript/Node.js runtime with
a Python package, LangGraph orchestration, and a dedicated conda environment
named `enzyagent`.

## Architecture

```text
Rich CLI / headless mode
        |
Session + settings + commands + skills
        |
LangGraph StateGraph
        |
LLM decision <-> local tools <-> permission policy
```

Core modules:

- `src/enzyagent/agent.py` builds the LangGraph tool loop.
- `src/enzyagent/tools.py` implements file, shell, web, MCP, task, memory, and team tools.
- `src/enzyagent/cli.py` provides REPL, headless, session, slash-command, and output modes.
- `src/enzyagent/settings.py` loads user/project settings and model profiles.
- `src/enzyagent/extensions.py` loads skills, user commands, agents, and output styles.

## Preserved Easy Agent Features

- CLI and headless print mode: `enzyagent` or old-compatible `agent`, `-p`, `--output-format text/json/stream-json`
- LangGraph agentic loop with local tool execution
- Rich terminal REPL
- Session persistence and `--resume`
- Context compaction via `/compact`
- Project/user settings with model profiles, `env`, `additionalDirectories`, and `respectGitignore`
- Skills, user commands, output styles, and agent definitions from `.easy-agent/`
- Hooks from settings on tool lifecycle events
- Lifecycle hooks: `SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `Stop`
- Project context from `AGENT.md` / `CLAUDE.md` and persistent `.easy-agent/memory.md`
- Permission modes: `default`, `plan`, `auto`
- File history snapshots and restore
- Todo/task/memory tools, with tasks stored in `.easy-agent/tasks.json`
- Web fetch/search tools
- MultiEdit
- MCP resource registry from `.mcp.json`
- PowerShell tool when `pwsh` or `powershell` is installed
- Sub-agent/team mailbox tool surface backed by persistent task and memory records
- Multimodal image attachments with `--image`
- Built-in commands: `/help`, `/clear`, `/compact`, `/history`, `/skills`, `/agents`, `/commands`, `/output-style`, `/mcp`, `/config list|get|set`, `/mode`, `/model`, `/hooks`, `/permissions`, `/diff`, `/context`, `/file-history`, `/tasks`, `/memory`, `/session-export`, `/rewind`, `/diagnostics`

## Environment

Create or update the project environment:

```bash
conda env create -f environment.yml
conda activate enzyagent
```

If it already exists:

```bash
conda env update -n enzyagent -f environment.yml --prune
conda activate enzyagent
```

## Model Configuration

Set a model directly:

```bash
export ENZYAGENT_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="..."
```

For a local Ollama model, EnzyAgent also accepts Ollama-native defaults:

```bash
export OLLAMA_MODEL="qwen3.5:35b"
export OLLAMA_BASE_URL="http://localhost:11434"
```

Or use `.easy-agent/settings.json`:

```json
{
  "defaultModel": "gpt",
  "env": {
    "EXAMPLE_FLAG": "enabled"
  },
  "additionalDirectories": ["/tmp/shared-workspace"],
  "respectGitignore": true,
  "models": {
    "gpt": {
      "protocol": "openai-chat",
      "model": "gpt-4o-mini",
      "baseURL": "https://api.openai.com/v1",
      "apiKey": "${OPENAI_API_KEY}"
    },
    "claude": {
      "protocol": "anthropic",
      "model": "claude-sonnet-4-5",
      "apiKey": "${ANTHROPIC_AUTH_TOKEN}"
    },
    "gemini": {
      "protocol": "gemini",
      "model": "gemini-2.5-pro",
      "apiKey": "${GEMINI_API_KEY}"
    }
  }
}
```

## Usage

One-shot:

```bash
enzyagent --model gpt -p "Inspect this project."
agent --model gpt -p "Inspect this project."
enzyagent --model gpt -p "Summarize this screenshot" --image ./screen.png
enzyagent --model gpt -p "Return JSON" --output-format json
```

Interactive:

```bash
enzyagent --model gpt
enzyagent --model gpt --resume
enzyagent --model gpt --plan
enzyagent --model gpt --auto
```

## Extension Files

Project-local extensions live under `.easy-agent/`:

```text
.easy-agent/
├── settings.json
├── skills/<name>.md
├── commands/<name>.md
├── agents/<name>.md
└── output-styles/<name>.md
```

Markdown files support YAML frontmatter. Command and skill bodies support
`$ARGUMENTS`, `$1`, `$2`, and so on.

## Verification

```bash
pytest
ruff check .
python -m compileall -q src tests
```

See `docs/review-and-migration.md` for the migration rationale and feature
mapping.
