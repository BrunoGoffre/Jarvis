"""Plugin: Get current weather — uses wttr.in (whitelisted network endpoint).

wttr.in is a free weather service that requires no API key.
This is a WHITELISTED network exception — the only HTTP request Herald makes
besides edge-tts.
"""

import json
import urllib.request
import urllib.error

from herald.actions.plugin import Action, ActionResult

# Whitelisted endpoint — the ONLY domain this plugin contacts
WEATHER_API = "https://wttr.in"
DEFAULT_LOCATION = "Buenos Aires"  # Change to your city


def _fetch_weather(location: str) -> dict | None:
    """Fetch weather data from wttr.in (JSON format)."""
    from urllib.parse import quote
    url = f"{WEATHER_API}/{quote(location)}?format=j1&lang=es"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Herald/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError):
        return None


def _weather_phrase(temp: str, description: str, location: str) -> str:
    """Generate a natural weather description in Spanish."""
    temp_int = int(temp) if temp.isdigit() else 0

    if temp_int <= 5:
        advice = "Hace mucho frío, abrigate bien."
    elif temp_int <= 15:
        advice = "Está fresco, llevá algo de abrigo."
    elif temp_int <= 25:
        advice = "El clima está agradable."
    elif temp_int <= 32:
        advice = "Hace calor, mantenete hidratado."
    else:
        advice = "Hace mucho calor, cuidado con el sol."

    return f"En {location} hay {temp} grados y {description}. {advice}"


class GetWeather(Action):
    name = "get_weather"
    description = "Gets the current weather for a location"
    requires_confirmation = False
    llm_hint = (
        "Use when the user asks about the weather, temperature, or climate. "
        "Example: 'como esta el clima', 'que temperatura hace', 'va a llover'"
    )

    class Params(Action.Params):
        location: str = DEFAULT_LOCATION

    async def execute(self, params) -> ActionResult:
        location = params.location or DEFAULT_LOCATION
        data = _fetch_weather(location)

        if data is None:
            return ActionResult(
                success=False,
                message="No pude obtener el clima. Verificá tu conexión a internet.",
            )

        try:
            current = data["current_condition"][0]
            temp = current.get("temp_C", "?")

            # Get Spanish description
            desc_list = current.get("lang_es", [])
            if desc_list:
                description = desc_list[0].get("value", "sin datos")
            else:
                description = current.get("weatherDesc", [{}])[0].get("value", "sin datos")

            message = _weather_phrase(temp, description.lower(), location)

            return ActionResult(
                success=True,
                message=message,
                data={"spoken": True, "temp_c": temp, "description": description},
            )
        except (KeyError, IndexError):
            return ActionResult(
                success=False,
                message="No pude interpretar los datos del clima.",
            )
