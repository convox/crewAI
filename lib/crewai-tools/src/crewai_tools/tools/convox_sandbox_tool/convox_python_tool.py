from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.convox_sandbox_tool.convox_base_tool import (
    ConvoxBaseTool,
    execute_response_to_dict,
)


class ConvoxPythonToolSchema(BaseModel):
    code: str = Field(
        ...,
        description="Python source to execute inside the sandbox.",
    )
    argv: list[str] | None = Field(
        default=None,
        description="Optional argv passed to the script (forwarded as params.argv).",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables for the run (forwarded as params.env).",
    )
    timeout: int | None = Field(
        default=None,
        description=(
            "Maximum seconds to wait for the code to finish. Defaults to 10 "
            "seconds; 0 means no limit."
        ),
    )


class ConvoxPythonTool(ConvoxBaseTool):
    """Run Python source inside a Convox sandbox."""

    name: str = "Convox Sandbox Python"
    description: str = (
        "Execute a block of Python code inside a Convox sandbox and return the "
        "exit code, captured output, and any produced artifacts. Use this for "
        "data processing, quick scripts, or analysis that should run in an "
        "isolated environment."
    )
    args_schema: type_[BaseModel] = ConvoxPythonToolSchema

    def _run(
        self,
        code: str,
        argv: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> Any:
        sandbox, should_delete = self._acquire_sandbox()
        try:
            params = self._build_code_run_params(argv=argv, env=env)
            response = sandbox.process.code_run(code, params=params, timeout=timeout)
            return execute_response_to_dict(response)
        finally:
            self._release_sandbox(sandbox, should_delete)

    def _build_code_run_params(
        self,
        argv: list[str] | None,
        env: dict[str, str] | None,
    ) -> Any | None:
        if argv is None and env is None:
            return None
        try:
            from convox_sandbox import CodeRunParams
        except ImportError as exc:
            raise ImportError(
                "Could not import convox_sandbox.CodeRunParams while building "
                "argv/env for sandbox.process.code_run. Install or upgrade the SDK "
                "with: pip install -U 'crewai-tools[convox]'"
            ) from exc
        kwargs: dict[str, Any] = {}
        if argv is not None:
            kwargs["argv"] = argv
        if env is not None:
            kwargs["env"] = env
        return CodeRunParams(**kwargs)
