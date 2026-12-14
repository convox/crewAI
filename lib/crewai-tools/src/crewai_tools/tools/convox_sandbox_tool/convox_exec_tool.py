from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.convox_sandbox_tool.convox_base_tool import (
    ConvoxBaseTool,
    execute_response_to_dict,
)


class ConvoxExecToolSchema(BaseModel):
    command: str = Field(..., description="Shell command to execute in the sandbox.")
    cwd: str | None = Field(
        default=None,
        description="Working directory to run the command in. Defaults to the sandbox work dir.",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this command.",
    )
    timeout: int | None = Field(
        default=None,
        description=(
            "Maximum seconds to wait for the command to finish. Defaults to 10 "
            "seconds; 0 means no limit. Raise it for installs and builds."
        ),
    )


class ConvoxExecTool(ConvoxBaseTool):
    """Run a shell command inside a Convox sandbox."""

    name: str = "Convox Sandbox Exec"
    description: str = (
        "Execute a shell command inside a Convox sandbox and return the exit "
        "code and combined output. Use this to run builds, package installs, "
        "git operations, or any one-off shell command."
    )
    args_schema: type_[BaseModel] = ConvoxExecToolSchema

    def _run(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> Any:
        sandbox, should_delete = self._acquire_sandbox()
        try:
            response = sandbox.process.exec(
                command,
                cwd=cwd,
                env=env,
                timeout=timeout,
            )
            return execute_response_to_dict(response)
        finally:
            self._release_sandbox(sandbox, should_delete)
