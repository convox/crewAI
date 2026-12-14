# Convox Sandbox Tools

Run shell commands, execute Python, and manage files inside a [Convox](https://convox.com/) sandbox. Convox sandboxes are isolated environments on your own Convox racks: standard containers by default, or gVisor when the rack sets a runtime class.

Three tools are provided so you can pick what the agent actually needs:

- **`ConvoxExecTool`** — run a shell command (`sandbox.process.exec`).
- **`ConvoxPythonTool`** — run a Python script (`sandbox.process.code_run`).
- **`ConvoxFileTool`** — read / write / list / delete files (`sandbox.fs.*`).

## Installation

```shell
uv add "crewai-tools[convox]"
# or
pip install "crewai-tools[convox]"
```

Set a Convox deploy key with Sandbox access:

```shell
export CONVOX_DEPLOY_KEY="..."
```

`CONVOX_API_URL` and `CONVOX_TARGET` (the Convox rack to run sandboxes on) are also respected if set.

## Sandbox lifecycle

All three tools share the same lifecycle controls from `ConvoxBaseTool`:

| Mode | When the sandbox is created | When it is deleted |
| --- | --- | --- |
| **Ephemeral** (default, `persistent=False`) | On every `_run` call | At the end of that same call |
| **Persistent** (`persistent=True`) | Lazily on first use | At process exit (via `atexit`), or manually via `tool.close()` |
| **Attach** (`sandbox_id="…"`) | Never — the tool attaches to an existing sandbox | Never — the tool will not delete a sandbox it did not create |

Commands time out after 10 seconds unless you pass `timeout` (0 means no limit).

Ephemeral mode is the safe default: nothing leaks if the agent forgets to clean up. Use persistent mode when you want filesystem state or installed packages to carry across steps — this is typical when pairing `ConvoxFileTool` with `ConvoxExecTool`.

## Examples

```python
from crewai_tools import ConvoxExecTool, ConvoxFileTool, ConvoxPythonTool

print(ConvoxPythonTool().run(code="print(sum(range(10)))"))

exec_tool = ConvoxExecTool(persistent=True)
exec_tool.run(command="pip install httpx -q", timeout=120)
file_tool = ConvoxFileTool(sandbox_id=exec_tool.active_sandbox_id)
file_tool.run(action="write", path="/home/convox/script.py", content="import httpx; print(httpx.__version__)")
print(exec_tool.run(command="python /home/convox/script.py"))
```
