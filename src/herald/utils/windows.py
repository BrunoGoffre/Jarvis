"""Windows utilities — move windows to specific monitors."""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import time


def get_monitors() -> list[dict]:
    """Get all monitors with their positions and sizes."""
    monitors = []

    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.c_ulong, ctypes.c_ulong,
        ctypes.POINTER(ctypes.wintypes.RECT), ctypes.c_double,
    )

    def callback(hMonitor, hdcMonitor, lprcMonitor, dwData):
        rect = lprcMonitor.contents
        monitors.append({
            "left": rect.left,
            "top": rect.top,
            "width": rect.right - rect.left,
            "height": rect.bottom - rect.top,
        })
        return True

    ctypes.windll.user32.EnumDisplayMonitors(
        None, None, MONITORENUMPROC(callback), 0
    )
    return monitors


def find_window_by_title(title_part: str) -> int | None:
    """Find a window handle by partial title match."""
    EnumWindows = ctypes.windll.user32.EnumWindows
    GetWindowTextW = ctypes.windll.user32.GetWindowTextW
    IsWindowVisible = ctypes.windll.user32.IsWindowVisible

    WNDENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM,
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


def move_window_to_monitor(
    title_part: str,
    monitor_index: int,
    maximize: bool = True,
    retries: int = 10,
    retry_delay: float = 0.5,
) -> bool:
    """Move a window to a specific monitor (1-indexed).

    Args:
        title_part: partial window title to match
        monitor_index: 1-based monitor index
        maximize: whether to maximize the window on that monitor
        retries: number of attempts to find the window
        retry_delay: seconds between retries

    Returns:
        True if window was moved successfully
    """
    monitors = get_monitors()
    if monitor_index < 1 or monitor_index > len(monitors):
        return False

    mon = monitors[monitor_index - 1]

    # Retry loop — window may not exist yet (just opened)
    hwnd = None
    for _ in range(retries):
        hwnd = find_window_by_title(title_part)
        if hwnd:
            break
        time.sleep(retry_delay)

    if not hwnd:
        return False

    user32 = ctypes.windll.user32

    # Restore window first (can't move maximized windows)
    SW_RESTORE = 9
    user32.ShowWindow(hwnd, SW_RESTORE)
    time.sleep(0.1)

    # Move to target monitor
    user32.MoveWindow(
        hwnd,
        mon["left"] + 10,   # slight offset from edge
        mon["top"] + 10,
        mon["width"] - 20,
        mon["height"] - 20,
        True,
    )

    # Maximize if requested
    if maximize:
        time.sleep(0.1)
        SW_MAXIMIZE = 3
        user32.ShowWindow(hwnd, SW_MAXIMIZE)

    return True
