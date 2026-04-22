"""Plugin: Type text into the active window or a specific application."""

import ctypes
import ctypes.wintypes
import subprocess
import time

from herald.actions.plugin import Action, ActionResult

WM_CHAR = 0x0102
KEYEVENTF_KEYUP = 0x0002
VK_RETURN = 0x0D
CREATE_NO_WINDOW = 0x08000000


def _find_window_by_title(title_part):
    """Find a window by partial title match."""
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
            if title_part.lower() in buf.value.lower():
                found.append(hwnd)
        return True

    EnumWindows(WNDENUMPROC(callback), 0)
    return found[0] if found else None


def _focus_window(hwnd):
    """Bring window to foreground."""
    user32 = ctypes.windll.user32
    user32.ShowWindow(hwnd, 9)  # SW_RESTORE
    time.sleep(0.1)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.3)


def _type_text(text):
    """Type text into the foreground window via WM_CHAR messages."""
    hwnd = ctypes.windll.user32.GetForegroundWindow()
    for char in text:
        if char == "\n":
            # Send Enter key
            ctypes.windll.user32.keybd_event(VK_RETURN, 0, 0, 0)
            time.sleep(0.02)
            ctypes.windll.user32.keybd_event(VK_RETURN, 0, KEYEVENTF_KEYUP, 0)
        else:
            ctypes.windll.user32.PostMessageW(hwnd, WM_CHAR, ord(char), 0)
        time.sleep(0.01)


class TypeText(Action):
    name = "type_text"
    description = "Types text into an application window"
    requires_confirmation = False
    llm_hint = (
        "Use when the user wants to write/type text into an application. "
        "For example: 'write hello world in notepad', 'type a letter in notepad', "
        "'escribi un texto en el bloc de notas'. "
        "Set app to the target application name (notepad, etc). "
        "Set text to what should be typed."
    )

    class Params(Action.Params):
        app: str = "notepad"
        text: str = ""

    async def execute(self, params) -> ActionResult:
        app = params.app.strip().lower()
        text = params.text.strip()

        if not text:
            return ActionResult(success=False, message="No text to write")

        # Map common names to search terms for window title
        title_searches = {
            "notepad": ["notepad", "bloc de notas", "sin título"],
            "bloc de notas": ["notepad", "bloc de notas", "sin título"],
            "notas": ["notepad", "bloc de notas"],
        }
        searches = title_searches.get(app, [app])

        # Try to find the app window
        hwnd = None
        for search in searches:
            hwnd = _find_window_by_title(search)
            if hwnd:
                break

        if not hwnd:
            # Try to open the app first
            app_exe = "notepad.exe" if "notepad" in app or "notas" in app else app
            try:
                subprocess.Popen(
                    [app_exe],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(1.5)
                for search in searches:
                    hwnd = _find_window_by_title(search)
                    if hwnd:
                        break
            except Exception:
                pass

        if not hwnd:
            return ActionResult(success=False, message=f"Could not find or open {app}")

        # Focus the window and type
        _focus_window(hwnd)
        _type_text(text)

        return ActionResult(success=True, message=f"Typed text in {app}")
