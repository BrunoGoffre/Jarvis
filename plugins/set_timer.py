"""Plugin: Set a countdown timer with notification."""

from __future__ import annotations

import asyncio

from herald.actions.plugin import Action, ActionResult


class SetTimer(Action):
    name = "set_timer"
    description = "Sets a countdown timer that sends a notification when done"
    requires_confirmation = False
    llm_hint = "Use when the user wants to set a timer, reminder, or countdown"

    class Params(Action.Params):
        duration_seconds: int
        label: str = "Timer"

    async def execute(self, params: Params) -> ActionResult:
        async def _timer() -> None:
            await asyncio.sleep(params.duration_seconds)
            try:
                from plyer import notification

                notification.notify(
                    title="Herald Timer",
                    message=f"{params.label} — {params.duration_seconds}s elapsed!",
                    timeout=10,
                )
            except Exception:
                pass  # Notification failed, timer still completed

        asyncio.create_task(_timer())
        minutes = params.duration_seconds // 60
        seconds = params.duration_seconds % 60
        time_str = f"{minutes}m {seconds}s" if minutes else f"{seconds}s"
        return ActionResult(
            success=True,
            message=f"Timer set: {params.label} for {time_str}",
        )
