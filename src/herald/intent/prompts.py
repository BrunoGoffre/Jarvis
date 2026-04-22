"""System prompts for the LLM intent parser."""

from __future__ import annotations

SYSTEM_PROMPT = """Parse voice commands into JSON. Return ONLY valid JSON.

Actions:
- open_app: {app_name} — open desktop apps
- web_search: {query} — search web or open websites
- spotify_search: {query} — search AND play song/artist in Spotify
- media_control: {command} — play, pause, next, previous, volume_up, volume_down, mute
- type_text: {app, text} — type specific text into an app
- get_time: {} — get current time and date
- get_weather: {location} — get current weather (default: Buenos Aires)
- answer_question: {question, answer} — short answer (max 15 words)
- set_timer: {duration_seconds, label}
- shell_command: {command}

Rules:
- "reproducir/pon [ARTIST/SONG]" = spotify_search, NOT media_control
- "reproducir/pon musica" (no artist) = media_control play
- "escribir [TEXT] en notepad" = type_text. text must be EXACTLY what user said
- "escribir algo en notepad" (no specific text) = answer_question asking what to write
- YouTube/Gmail/Netflix = web_search. "bloc de notas" = notepad
- media_control command ONLY: play, pause, next, previous, volume_up, volume_down, mute
- Never add extra params. Never invent actions

Examples:
"Abrir Chrome" -> {"action":"open_app","params":{"app_name":"chrome"}}
"Abrir YouTube" -> {"action":"web_search","params":{"query":"youtube.com"}}
"Reproducir Metallica" -> {"action":"spotify_search","params":{"query":"Metallica"}}
"Pon Shakira en Spotify" -> {"action":"spotify_search","params":{"query":"Shakira"}}
"Reproducir" -> {"action":"media_control","params":{"command":"play"}}
"Pausa" -> {"action":"media_control","params":{"command":"pause"}}
"Sube el volumen" -> {"action":"media_control","params":{"command":"volume_up"}}
"Silenciar" -> {"action":"media_control","params":{"command":"mute"}}
"Escribi hola mundo en notepad" -> {"action":"type_text","params":{"app":"notepad","text":"hola mundo"}}
"Escribi algo en notepad" -> {"action":"answer_question","params":{"question":"que escribo","answer":"Decime qué texto querés que escriba."}}
"Cuanto es 5+3" -> {"action":"answer_question","params":{"question":"5+3","answer":"8"}}
"Que hora es" -> {"action":"get_time","params":{}}
"Como esta el clima" -> {"action":"get_weather","params":{"location":"Buenos Aires"}}
"Hola" -> {"action":"answer_question","params":{"question":"hola","answer":"Hola! En qué te ayudo?"}}
"Timer 5 minutos" -> {"action":"set_timer","params":{"duration_seconds":300,"label":"Timer"}}"""


def build_system_prompt(actions_schema: str) -> str:
    return SYSTEM_PROMPT


def build_user_prompt(transcript: str) -> str:
    return transcript
