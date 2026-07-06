# EnzyAgent

EnzyAgent 是 Easy Agent 的纯 Python 重写版本：保留 Easy Agent 的 Coding Agent 功能面，同时把 TypeScript/Node.js 运行时替换为 Python 包、LangGraph 编排和名为 `enzyagent` 的专用 conda 环境。

## 架构

```text
Rich CLI / headless mode
        |
Session + settings + commands + skills
        |
LangGraph StateGraph
        |
LLM 决策 <-> 本地工具 <-> 权限策略
```

核心模块：

- `src/enzyagent/agent.py` 构建 LangGraph 工具循环。
- `src/enzyagent/tools.py` 实现文件、shell、web、MCP、任务、记忆和团队工具。
- `src/enzyagent/cli.py` 提供 REPL、headless、会话、slash command 和输出模式。
- `src/enzyagent/settings.py` 加载用户/项目配置与模型 profile。
- `src/enzyagent/extensions.py` 加载 skills、用户命令、agents 和 output styles。

## 保留的 Easy Agent 功能

- CLI 与 headless print mode：`enzyagent` 或兼容旧入口 `agent`、`-p`、`--output-format text/json/stream-json`
- 基于 LangGraph 的 agentic loop 与本地工具执行
- Rich 终端 REPL
- 会话持久化与 `--resume`
- `/compact` 上下文压缩
- 用户/项目 settings、模型 profiles、`env`、`additionalDirectories`、`respectGitignore`
- `.easy-agent/` 下的 skills、用户命令、output styles、agent definitions
- settings 驱动的 tool lifecycle hooks
- 生命周期 hooks：`SessionStart`、`UserPromptSubmit`、`PreToolUse`、`PostToolUse`、`Stop`
- 从 `AGENT.md` / `CLAUDE.md` 注入项目上下文，并持久化 `.easy-agent/memory.md`
- `default`、`plan`、`auto` 权限模式
- 写入/编辑前文件历史快照与恢复
- Todo、Task、Memory 工具，其中 Task 持久化到 `.easy-agent/tasks.json`
- Web fetch/search 工具
- MultiEdit
- `.mcp.json` MCP resource registry
- 安装了 `pwsh` 或 `powershell` 时可用的 PowerShell 工具
- 基于持久化 task 与 memory 记录的 sub-agent/team mailbox 工具面
- `--image` 多模态图片附件
- 内置命令：`/help`、`/clear`、`/compact`、`/history`、`/skills`、`/agents`、`/commands`、`/output-style`、`/mcp`、`/config list|get|set`、`/mode`、`/model`、`/hooks`、`/permissions`、`/diff`、`/context`、`/file-history`、`/tasks`、`/memory`、`/session-export`、`/rewind`、`/diagnostics`

## 环境

创建或更新项目环境：

```bash
conda env create -f environment.yml
conda activate enzyagent
```

如果环境已存在：

```bash
conda env update -n enzyagent -f environment.yml --prune
conda activate enzyagent
```

## 模型配置

直接设置模型：

```bash
export ENZYAGENT_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="..."
```

本地 Ollama 模型也可以直接用 Ollama 环境变量作为默认值：

```bash
export OLLAMA_MODEL="qwen3.5:35b"
export OLLAMA_BASE_URL="http://localhost:11434"
```

或使用 `.easy-agent/settings.json`：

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

## 使用

单次运行：

```bash
enzyagent --model gpt -p "审查这个项目。"
agent --model gpt -p "审查这个项目。"
enzyagent --model gpt -p "总结这张截图" --image ./screen.png
enzyagent --model gpt -p "返回 JSON" --output-format json
```

交互模式：

```bash
enzyagent --model gpt
enzyagent --model gpt --resume
enzyagent --model gpt --plan
enzyagent --model gpt --auto
```

## 扩展文件

项目级扩展放在 `.easy-agent/`：

```text
.easy-agent/
├── settings.json
├── skills/<name>.md
├── commands/<name>.md
├── agents/<name>.md
└── output-styles/<name>.md
```

Markdown 文件支持 YAML frontmatter。命令和 skill 正文支持 `$ARGUMENTS`、`$1`、`$2` 等参数替换。

## 验证

```bash
pytest
ruff check .
python -m compileall -q src tests
```

迁移 rationale 和功能映射见 `docs/review-and-migration.md`。
