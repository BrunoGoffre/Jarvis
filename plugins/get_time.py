"""Plugin: Get current time and date — 100% local, no network."""

from datetime import datetime

from herald.actions.plugin import Action, ActionResult

DAYS_ES = {
    "Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles",
    "Thursday": "jueves", "Friday": "viernes", "Saturday": "sábado",
    "Sunday": "domingo",
}

MONTHS_ES = {
    1: "enero", 2: "febrero", 3: "marzo", 4: "abril", 5: "mayo",
    6: "junio", 7: "julio", 8: "agosto", 9: "septiembre",
    10: "octubre", 11: "noviembre", 12: "diciembre",
}


class GetTime(Action):
    name = "get_time"
    description = "Gets the current time and/or date"
    requires_confirmation = False
    llm_hint = (
        "Use when the user asks what time it is, what day it is, "
        "or the current date. Example: 'que hora es', 'what time is it'"
    )

    class Params(Action.Params):
        pass

    async def execute(self, params) -> ActionResult:
        now = datetime.now()
        day_name = DAYS_ES.get(now.strftime("%A"), now.strftime("%A"))
        month_name = MONTHS_ES.get(now.month, str(now.month))
        hour = now.hour
        minute = now.minute

        # Natural time description
        if minute == 0:
            time_str = f"las {hour} en punto"
        else:
            time_str = f"las {hour} y {minute:02d}"

        message = f"Son {time_str}, {day_name} {now.day} de {month_name}"

        return ActionResult(
            success=True,
            message=message,
            data={"spoken": True},
        )
