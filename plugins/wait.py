"""Plugin: Wait/delay — used in routines for timing."""

import asyncio

from herald.actions.plugin import Action, ActionResult


class Wait(Action):
    name = "wait"
    description = "Waits for a specified number of seconds"
    requires_confirmation = False
    llm_hint = "Internal use — pause between routine steps"

    class Params(Action.Params):
        seconds: float = 1.0

    async def execute(self, params) -> ActionResult:
        await asyncio.sleep(params.seconds)
        return ActionResult(success=True, message=f"Waited {params.seconds}s")
