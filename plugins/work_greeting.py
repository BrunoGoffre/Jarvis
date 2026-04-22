"""Plugin: Work greeting — combines saludo + hora + clima in one spoken message."""

from datetime import datetime

from herald.actions.plugin import Action, ActionResult

DAYS_ES = {
    "Monday": "lunes", "Tuesday": "martes", "Wednesday": "miércoles",
    "Thursday": "jueves", "Friday": "viernes", "Saturday": "sábado",
    "Sunday": "domingo",
}

MOTIVATIONAL = [
    "Vamos con toda la energía hoy.",
    "Hoy va a ser un gran día.",
    "Dale con todo, que hoy se logran cosas.",
    "Arrancamos con todo.",
]


def _get_weather_text(location: str) -> str:
    """Get weather as text. Returns empty string on failure."""
    try:
        import json
        import urllib.request
        from urllib.parse import quote
        url = f"https://wttr.in/{quote(location)}?format=j1&lang=es"
        req = urllib.request.Request(url, headers={"User-Agent": "Herald/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        current = data["current_condition"][0]
        temp = current.get("temp_C", "?")
        desc_list = current.get("lang_es", [])
        if desc_list:
            desc = desc_list[0].get("value", "sin datos")
        else:
            desc = current.get("weatherDesc", [{}])[0].get("value", "sin datos")

        temp_int = int(temp) if temp.isdigit() else 20
        if temp_int <= 10:
            advice = "Abrigate bien que hace frío."
        elif temp_int <= 20:
            advice = "Está fresco pero agradable."
        elif temp_int <= 28:
            advice = "Lindo clima para trabajar."
        else:
            advice = "Hace calor, mantenete hidratado."

        return f"En {location} hay {temp} grados y {desc.lower()}. {advice}"
    except Exception:
        return ""


class WorkGreeting(Action):
    name = "work_greeting"
    description = "Says a complete work greeting with time, weather, and motivation"
    requires_confirmation = False
    llm_hint = "Internal use only — used by routines"

    class Params(Action.Params):
        name: str = "Rubén"
        location: str = "Buenos Aires"

    async def execute(self, params) -> ActionResult:
        now = datetime.now()
        day = DAYS_ES.get(now.strftime("%A"), now.strftime("%A"))
        hour = now.hour
        minute = now.minute

        if minute == 0:
            time_str = f"las {hour} en punto"
        else:
            time_str = f"las {hour} y {minute:02d}"

        # Build one continuous message
        parts = [
            f"Hola {params.name}, estoy listo para trabajar.",
            f"Son {time_str}, {day}.",
        ]

        weather = _get_weather_text(params.location)
        if weather:
            parts.append(weather)

        # Pick motivational phrase based on day
        motive = MOTIVATIONAL[now.day % len(MOTIVATIONAL)]
        parts.append(motive)
        parts.append("Esperando tus órdenes.")

        message = " ".join(parts)

        return ActionResult(
            success=True,
            message=message,
            data={"spoken": True},
        )
