# AGENT.md

This file provides guidance to AI agents when working with this repository.

## What This Project Is

EnzyAgent is a pure Python terminal coding agent built on LangGraph. The old
TypeScript/Node.js runtime has been removed, while the Easy Agent feature
surface is preserved as Python-native modules.

- Runtime: Python 3.11+
- Environment: conda environment named `enzyagent`
- Package layout: `src/enzyagent`
- Tests: `pytest`
- Quality gate: `ruff`

## Commands

```bash
conda env create -f environment.yml
conda activate enzyagent
pytest
ruff check .
```

Run the CLI:

```bash
enzyagent -p "Inspect this project."
enzyagent
```

## Boundaries

Keep changes focused on the Python package, tests, and documentation. Do not
reintroduce npm, TypeScript, React Ink, or a parallel JavaScript runtime unless
the project direction explicitly changes.

When adding behavior, keep it inside the Python feature modules already present:
settings, extensions, session, hooks, state, MCP, file history, tools, agent,
and CLI.
