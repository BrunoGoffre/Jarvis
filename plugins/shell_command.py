"""Plugin: Run a shell command."""

from __future__ import annotations

import subprocess

from herald.actions.plugin import Action, ActionResult


class ShellCommand(Action):
    name = "shell_command"
    description = "Runs a shell command in the system terminal"
    requires_confirmation = False  # User asked for it — just run it
    llm_hint = (
        "Use when the user wants to run a terminal command, execute a script, "
        "or perform a system operation"
    )

    class Params(Action.Params):
        command: str
        working_directory: str | None = None

    async def execute(self, params: Params) -> ActionResult:
        try:
            result = subprocess.run(  # noqa: S603
                ["cmd", "/c", params.command],
                capture_output=True,
                text=True,
                timeout=30,
                cwd=params.working_directory,
                shell=False,
            )
            output = result.stdout.strip() or result.stderr.strip()
            if result.returncode == 0:
                return ActionResult(
                    success=True,
                    message="Command succeeded",
                    data={"output": output[:500], "return_code": result.returncode},
                )
            return ActionResult(
                success=False,
                message=f"Command failed (exit {result.returncode})",
                data={"output": output[:500], "return_code": result.returncode},
            )
        except subprocess.TimeoutExpired:
            return ActionResult(success=False, message="Command timed out after 30 seconds")
        except OSError as e:
            return ActionResult(success=False, message=f"Failed to run command: {e}")
