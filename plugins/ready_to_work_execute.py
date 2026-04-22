"""Plugin: Ready to work — orchestrates everything in parallel.

Thread 1: Spotify → Highway to Hell → Monitor 2
Thread 2: Dashboards → Monitor 1 + Monitor 3 (secuencial por mismo título)
Main:     Greeting con hora + clima (habla mientras se abren)
"""

import threading

from herald.actions.plugin import Action, ActionResult
from herald.feedback.tts import speak_and_wait
from routines.ready_to_work import _open_spotify, _open_dashboards


def _get_greeting_text() -> str:
    """Build the full greeting text."""
    from datetime import datetime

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

    now = datetime.now()
    day = DAYS_ES.get(now.strftime("%A"), now.strftime("%A"))
    hour = now.hour
    minute = now.minute
    time_str = f"las {hour} en punto" if minute == 0 else f"las {hour} y {minute:02d}"

    parts = [
        "Hola Rubén, estoy listo para trabajar.",
        f"Son {time_str}, {day}.",
    ]

    try:
        import json
        import urllib.request
        from urllib.parse import quote
        url = f"https://wttr.in/{quote('Buenos Aires')}?format=j1&lang=es"
        req = urllib.request.Request(url, headers={"User-Agent": "Herald/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        current = data["current_condition"][0]
        temp = current.get("temp_C", "?")
        desc_list = current.get("lang_es", [])
        desc = desc_list[0].get("value", "sin datos") if desc_list else "sin datos"
        temp_int = int(temp) if temp.isdigit() else 20
        if temp_int <= 10:
            advice = "Abrigate bien que hace frío."
        elif temp_int <= 20:
            advice = "Está fresco pero agradable."
        elif temp_int <= 28:
            advice = "Lindo clima para trabajar."
        else:
            advice = "Hace calor, mantenete hidratado."
        parts.append(f"En Buenos Aires hay {temp} grados y {desc.lower()}. {advice}")
    except Exception:
        pass

    motive = MOTIVATIONAL[now.day % len(MOTIVATIONAL)]
    parts.append(motive)
    parts.append("Esperando tus órdenes.")

    return " ".join(parts)


class ReadyToWorkExecute(Action):
    name = "ready_to_work_execute"
    description = "Executes the full 'ready to work' routine in parallel"
    requires_confirmation = False
    llm_hint = "Internal use only"

    class Params(Action.Params):
        pass

    async def execute(self, params) -> ActionResult:
        # Launch Spotify and dashboards in parallel
        t1 = threading.Thread(target=_open_spotify, daemon=True)
        t2 = threading.Thread(target=_open_dashboards, daemon=True)

        t1.start()
        t2.start()

        # Speak greeting while windows are opening
        greeting = _get_greeting_text()
        speak_and_wait(greeting)

        # Wait for threads to finish
        t1.join(timeout=20)
        t2.join(timeout=20)

        return ActionResult(success=True, message="Ready to work!")
