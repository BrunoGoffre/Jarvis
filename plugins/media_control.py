"""Plugin: Control media playback (Spotify, etc.) via Windows media keys."""

from __future__ import annotations

import ctypes
import subprocess
import time

from herald.actions.plugin import Action, ActionResult

# Windows Virtual Key Codes for media keys
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_VOLUME_UP = 0xAF
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_MUTE = 0xAD

KEYEVENTF_KEYDOWN = 0x0000
KEYEVENTF_KEYUP = 0x0002


def _press_key(vk_code: int) -> None:
    """Simulate a key press and release."""
    ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_KEYDOWN, 0)
    time.sleep(0.05)
    ctypes.windll.user32.keybd_event(vk_code, 0, KEYEVENTF_KEYUP, 0)


def _is_running(process_name: str) -> bool:
    """Check if a process is running."""
    try:
        CREATE_NO_WINDOW = 0x08000000
        result = subprocess.run(
            ["tasklist", "/FI", f"IMAGENAME eq {process_name}"],
            capture_output=True, text=True, timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
        return process_name.lower() in result.stdout.lower()
    except Exception:
        return False


class MediaControl(Action):
    name = "media_control"
    description = "Controls media playback: play, pause, next, previous, volume"
    requires_confirmation = False
    llm_hint = (
        "Use when the user wants to play music, pause music, skip song, "
        "previous song, volume up, volume down, or mute. "
        "Works with Spotify, YouTube, and any media player."
    )

    class Params(Action.Params):
        command: str  # play, pause, toggle, next, previous, volume_up, volume_down, mute

    async def execute(self, params: Params) -> ActionResult:
        cmd = params.command.strip().lower()

        # Map Spanish/incorrect commands to valid ones
        command_aliases = {
            # Spanish
            "reproducir": "play", "reproduce": "play",
            "pausar": "pause", "pausa": "pause",
            "siguiente": "next", "skip": "next",
            "anterior": "previous", "repetir": "previous",
            "silenciar": "mute", "silence": "mute", "silencio": "mute",
            "subir": "volume_up", "subir volumen": "volume_up",
            "bajar": "volume_down", "bajar volumen": "volume_down",
            # Common LLM mistakes
            "preprobar": "play", "preproducir": "play",
            "aleatorio": "next", "random": "next",
        }
        cmd = command_aliases.get(cmd, cmd)

        actions = {
            "play": (VK_MEDIA_PLAY_PAUSE, "Playing"),
            "pause": (VK_MEDIA_PLAY_PAUSE, "Paused"),
            "toggle": (VK_MEDIA_PLAY_PAUSE, "Play/Pause toggled"),
            "next": (VK_MEDIA_NEXT_TRACK, "Next track"),
            "previous": (VK_MEDIA_PREV_TRACK, "Previous track"),
            "volume_up": (VK_VOLUME_UP, "Volume up"),
            "volume_down": (VK_VOLUME_DOWN, "Volume down"),
            "mute": (VK_VOLUME_MUTE, "Mute toggled"),
        }

        if cmd not in actions:
            return ActionResult(
                success=False,
                message=f"Unknown media command: {cmd}. Use: {', '.join(actions.keys())}",
            )

        vk_code, message = actions[cmd]
        _press_key(vk_code)
        return ActionResult(success=True, message=message)
