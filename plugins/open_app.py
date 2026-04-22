"""Plugin: Open a desktop application."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from herald.actions.plugin import Action, ActionResult

# Common app aliases → executable names to search for
APP_ALIASES: dict[str, list[str]] = {
    "chrome": ["chrome.exe"],
    "google chrome": ["chrome.exe"],
    "firefox": ["firefox.exe"],
    "brave": ["brave.exe"],
    "edge": ["msedge.exe"],
    "spotify": ["Spotify.exe"],
    "steam": ["steam.exe"],
    "discord": ["Discord.exe"],
    "slack": ["slack.exe"],
    "whatsapp": ["WhatsApp.exe"],
    "telegram": ["Telegram.exe"],
    "riot": ["RiotClientServices.exe"],
    "riot client": ["RiotClientServices.exe"],
    "league of legends": ["RiotClientServices.exe"],
    "valorant": ["RiotClientServices.exe"],
    "notepad": ["notepad.exe"],
    "calculator": ["calc.exe"],
    "explorer": ["explorer.exe"],
    "terminal": ["wt.exe"],
    "vscode": ["Code.exe"],
    "vs code": ["Code.exe"],
    "visual studio code": ["Code.exe"],
}

# Directories to search for executables
SEARCH_DIRS: list[Path] = [
    Path(os.environ.get("PROGRAMFILES", "C:\\Program Files")),
    Path(os.environ.get("PROGRAMFILES(X86)", "C:\\Program Files (x86)")),
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))),
    Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming"))),
]

# Start Menu directories for .lnk shortcut search
START_MENU_DIRS: list[Path] = [
    Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
    Path(os.environ.get("PROGRAMDATA", "C:\\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
]


class OpenApp(Action):
    name = "open_app"
    description = "Opens a desktop application by name"
    requires_confirmation = False
    llm_hint = "Use when the user wants to open, launch, or start an application"

    class Params(Action.Params):
        app_name: str

    async def execute(self, params: Params) -> ActionResult:
        app = params.app_name.strip().lower()

        # Strategy 1: Find a Start Menu shortcut (.lnk) — most reliable
        shortcut = _find_start_menu_shortcut(app)
        if shortcut:
            _launch(str(shortcut))
            return ActionResult(success=True, message=f"Opened {params.app_name}")

        # Strategy 2: Search for the executable in common directories
        exe_names = APP_ALIASES.get(app, [app + ".exe"])
        for exe_name in exe_names:
            exe_path = _find_exe(exe_name)
            if exe_path:
                _launch(str(exe_path))
                return ActionResult(success=True, message=f"Opened {params.app_name}")

        # Strategy 3: Try system PATH (for apps like notepad, calc, explorer)
        for exe_name in exe_names:
            if _is_in_path(exe_name):
                _launch(exe_name)
                return ActionResult(success=True, message=f"Opened {params.app_name}")

        return ActionResult(
            success=False,
            message=f"Could not find '{params.app_name}'",
        )


def _find_start_menu_shortcut(app_name: str) -> Path | None:
    """Search Start Menu for a .lnk shortcut matching the app name."""
    for menu_dir in START_MENU_DIRS:
        if not menu_dir.exists():
            continue
        for lnk in menu_dir.rglob("*.lnk"):
            if app_name in lnk.stem.lower():
                return lnk
    return None


def _find_exe(exe_name: str) -> Path | None:
    """Search common install directories for an executable."""
    for base in SEARCH_DIRS:
        if not base.exists():
            continue
        for pattern in [f"*/{exe_name}", f"*/*/{exe_name}", f"*/*/*/{exe_name}"]:
            matches = list(base.glob(pattern))
            if matches:
                return matches[0]
    return None


def _is_in_path(exe_name: str) -> bool:
    """Check if an executable is available in the system PATH."""
    try:
        CREATE_NO_WINDOW = 0x08000000
        result = subprocess.run(
            ["where", exe_name],
            capture_output=True,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        return result.returncode == 0
    except Exception:
        return False


def _launch(target: str) -> None:
    """Launch a verified file/shortcut. No blind 'start' — target must exist."""
    CREATE_NO_WINDOW = 0x08000000
    subprocess.Popen(
        ["cmd", "/c", "start", "", target],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=CREATE_NO_WINDOW,
        shell=False,
    )
