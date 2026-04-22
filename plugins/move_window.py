"""Plugin: Move a window to a specific monitor."""

from herald.actions.plugin import Action, ActionResult


class MoveWindow(Action):
    name = "move_window"
    description = "Moves a window to a specific monitor"
    requires_confirmation = False
    llm_hint = (
        "Use when the user wants to move a window to a specific monitor. "
        "Example: 'move Chrome to monitor 2'"
    )

    class Params(Action.Params):
        title: str  # Partial window title to match
        monitor: int = 1  # 1-indexed monitor number
        maximize: bool = True

    async def execute(self, params) -> ActionResult:
        from herald.utils.windows import move_window_to_monitor

        success = move_window_to_monitor(
            title_part=params.title,
            monitor_index=params.monitor,
            maximize=params.maximize,
        )

        if success:
            return ActionResult(
                success=True,
                message=f"Moved '{params.title}' to monitor {params.monitor}",
            )
        return ActionResult(
            success=False,
            message=f"Could not find window '{params.title}'",
        )
