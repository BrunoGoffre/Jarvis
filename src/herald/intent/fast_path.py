"""Regex fast-path for simple voice commands — resolves ~60% of commands without LLM.

Rule ordering is CRITICAL: rules are evaluated top-to-bottom, first match wins.
Media control rules (exact match "reproducir") MUST come before Spotify rules
("reproducir {query}") because anchored patterns take priority over capture groups.

Tests MUST cover overlap cases (e.g., "reproducir" vs "reproducir Metallica").
"""

from __future__ import annotations

import re
from typing import Callable

import structlog

logger = structlog.get_logger()


class ParsedIntent:
    """Minimal intent for fast-path (same interface as parser.ParsedIntent)."""

    def __init__(self, action: str, params: dict[str, object]) -> None:
        self.action = action
        self.params = params

    def __repr__(self) -> str:
        return f"ParsedIntent(action={self.action!r}, params={self.params!r})"


# Type alias for param factory
_ParamsFn = Callable[[re.Match[str]], dict[str, object]]

# ---------------------------------------------------------------------------
# Rules: (compiled regex, action name, params factory)
# ORDER MATTERS — first match wins.
# ---------------------------------------------------------------------------

_RULES: list[tuple[re.Pattern[str], str, _ParamsFn]] = [
    # === Media control (exact matches first) ===
    (re.compile(r"^(?:pausa|pause|pausar)$", re.I),
     "media_control", lambda m: {"command": "pause"}),

    (re.compile(r"^(?:reproducir|play|pon m[uú]sica|resume)$", re.I),
     "media_control", lambda m: {"command": "play"}),

    (re.compile(r"^(?:siguiente|next|siguiente canci[oó]n|skip)$", re.I),
     "media_control", lambda m: {"command": "next"}),

    (re.compile(r"^(?:anterior|previous|atr[aá]s)$", re.I),
     "media_control", lambda m: {"command": "previous"}),

    (re.compile(r"^(?:sub[eií]r?\s*(?:el\s*)?volumen|volume\s*up|m[aá]s\s*(?:fuerte|volumen))$", re.I),
     "media_control", lambda m: {"command": "volume_up"}),

    (re.compile(r"^(?:baj[aá]r?\s*(?:el\s*)?volumen|volume\s*down|m[aá]s\s*(?:bajo|despacio))$", re.I),
     "media_control", lambda m: {"command": "volume_down"}),

    (re.compile(r"^(?:silenciar|mute|mutear|silencio)$", re.I),
     "media_control", lambda m: {"command": "mute"}),

    # === Open app ===
    (re.compile(r"^(?:abr[ií]r?|open)\s+(.+)$", re.I),
     "open_app", lambda m: {"app_name": m.group(1).strip().lower()}),

    # === Spotify (must come AFTER media_control exact matches) ===
    (re.compile(r"^(?:reproducir|pon|play|escuchar)\s+(.+?)(?:\s+en\s+spotify)?$", re.I),
     "spotify_search", lambda m: {"query": m.group(1).strip()}),

    # === Timer ===
    (re.compile(
        r"^(?:timer|temporizador|alarma)\s+(?:de\s+)?(\d+)\s*"
        r"(minutos?|minutes?|min|segundos?|seconds?|sec|horas?|hours?|hr?)$",
        re.I,
    ), "set_timer", lambda m: {
        "duration_seconds": int(m.group(1)) * (
            3600 if m.group(2).lower().startswith("h") else
            60 if m.group(2).lower().startswith("m") else 1
        ),
        "label": "Timer",
    }),

    # === Web search ===
    (re.compile(r"^(?:buscar?|search|googlear?)\s+(.+)$", re.I),
     "web_search", lambda m: {"query": m.group(1).strip()}),
]


def try_fast_path(transcript: str) -> ParsedIntent | None:
    """Try to resolve intent via regex. Returns None if no match (falls through to LLM).

    This function runs in < 1ms for all inputs.
    Strips trailing punctuation since Whisper often appends periods.
    """
    text = transcript.strip().rstrip(".,!?;:")
    if not text:
        return None

    for pattern, action, params_fn in _RULES:
        match = pattern.match(text)
        if match:
            intent = ParsedIntent(action=action, params=params_fn(match))
            logger.debug("fast_path.matched", action=action, transcript=text)
            return intent

    return None
