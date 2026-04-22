"""Plugin: Spotify controls — search, play by URI, and keyboard fallback.

Supports three modes:
1. URI play — instant playback via spotify: protocol (most reliable)
2. Search + navigate — search and try to play first result
3. Media keys — basic play/pause/next via keyboard simulation
"""

import ctypes
import ctypes.wintypes
import subprocess
import time
from urllib.parse import quote

from herald.actions.plugin import Action, ActionResult

CREATE_NO_WINDOW = 0x08000000
KEYEVENTF_KEYUP = 0x0002
VK_RETURN = 0x0D
VK_DOWN = 0x28
VK_CONTROL = 0x11
VK_L = 0x4C
WM_CHAR = 0x0102


def _find_spotify_window():
    """Find Spotify window by title match."""
    EnumWindows = ctypes.windll.user32.EnumWindows
    GetWindowTextW = ctypes.windll.user32.GetWindowTextW
    IsWindowVisible = ctypes.windll.user32.IsWindowVisible
    WNDENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM
    )
    found = []

    def callback(hwnd, _lparam):
        if IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(256)
            GetWindowTextW(hwnd, buf, 256)
            if "spotify" in buf.value.lower():
                found.append(hwnd)
        return True

    EnumWindows(WNDENUMPROC(callback), 0)
    return found[0] if found else None


def _focus_spotify():
    """Bring Spotify to foreground."""
    hwnd = _find_spotify_window()
    if not hwnd:
        try:
            subprocess.run(
                ["powershell", "-Command",
                 '(New-Object -ComObject WScript.Shell).AppActivate("Spotify")'],
                capture_output=True, timeout=3, creationflags=CREATE_NO_WINDOW,
            )
            time.sleep(0.5)
            hwnd = _find_spotify_window()
        except Exception:
            pass
    if not hwnd:
        return False
    user32 = ctypes.windll.user32
    user32.ShowWindow(hwnd, 9)
    time.sleep(0.1)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.3)
    return True


def _press_key(vk):
    ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
    time.sleep(0.05)
    ctypes.windll.user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)


def _type_text(text):
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    for char in text:
        ctypes.windll.user32.PostMessageW(hwnd, WM_CHAR, ord(char), 0)
        time.sleep(0.02)


# Known Spotify URIs for common requests in routines
KNOWN_URIS: dict[str, str] = {
    "ac/dc highway to hell": "spotify:track:2zYzyRzz6pRmhPzyfMEC8s",
    "highway to hell": "spotify:track:2zYzyRzz6pRmhPzyfMEC8s",
    "ac dc highway to hell": "spotify:track:2zYzyRzz6pRmhPzyfMEC8s",
    "ac/dc": "spotify:artist:711MCceyCBcFnzjGY4Q7Un",
    "ac dc": "spotify:artist:711MCceyCBcFnzjGY4Q7Un",
}


class SpotifySearch(Action):
    name = "spotify_search"
    description = "Searches for and plays a song/artist in Spotify"
    requires_confirmation = False
    llm_hint = (
        "Use when the user wants to play a specific song, artist, album, "
        "or playlist in Spotify."
    )

    class Params(Action.Params):
        query: str

    async def execute(self, params) -> ActionResult:
        query = params.query.strip()
        query_lower = query.lower()

        # Method 1: Known URI — instant reliable playback
        if query_lower in KNOWN_URIS:
            uri = KNOWN_URIS[query_lower]
            return self._play_uri(uri, query)

        # Method 2: Search via spotify: protocol + navigate to play
        return self._search_and_play(query)

    def _play_uri(self, uri: str, display_name: str) -> ActionResult:
        """Play a known Spotify URI via browser (most reliable method).

        Opens the Spotify web link in Brave browser, which triggers
        Spotify Desktop to play the correct track.
        """
        try:
            # Convert spotify:track:ID to full Spotify web URL
            if uri.startswith("spotify:track:"):
                track_id = uri.split(":")[-1]
                url = f"https://open.spotify.com/intl-es/track/{track_id}"
            elif uri.startswith("spotify:artist:"):
                artist_id = uri.split(":")[-1]
                url = f"https://open.spotify.com/intl-es/artist/{artist_id}"
            elif uri.startswith("spotify:album:"):
                album_id = uri.split(":")[-1]
                url = f"https://open.spotify.com/intl-es/album/{album_id}"
            else:
                url = uri

            # Open via Brave — Spotify Desktop intercepts and plays correctly
            subprocess.Popen(
                ["cmd", "/c", "start", "brave", url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, shell=False,
            )
            return ActionResult(success=True, message=f"Playing: {display_name}")
        except Exception as e:
            return ActionResult(success=False, message=f"Could not play: {e}")

    def _search_and_play(self, query: str) -> ActionResult:
        """Search Spotify and try to play the first result."""
        # Open search via URI protocol
        uri = f"spotify:search:{quote(query)}"
        subprocess.Popen(
            ["cmd", "/c", "start", "", uri],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, shell=False,
        )

        # Wait for results to load
        time.sleep(3.0)

        # Focus and try to play first result
        if _focus_spotify():
            time.sleep(0.3)
            # Ctrl+L to focus search, then navigate down to first song
            ctypes.windll.user32.keybd_event(VK_CONTROL, 0, 0, 0)
            time.sleep(0.05)
            ctypes.windll.user32.keybd_event(VK_L, 0, 0, 0)
            time.sleep(0.05)
            ctypes.windll.user32.keybd_event(VK_L, 0, KEYEVENTF_KEYUP, 0)
            ctypes.windll.user32.keybd_event(VK_CONTROL, 0, KEYEVENTF_KEYUP, 0)
            time.sleep(0.5)

            # Tab to results area, then Enter to play
            _press_key(VK_DOWN)
            time.sleep(0.1)
            _press_key(VK_RETURN)

            return ActionResult(success=True, message=f"Playing: {query}")

        return ActionResult(
            success=True,
            message=f"Searched: {query} (auto-play may not have worked)",
        )
