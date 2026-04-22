"""Routine: Estás listo para trabajar?

Thread 1: Spotify → Highway to Hell → Monitor 2
Thread 2: Dashboards secuenciales (mismo título, hay que mover uno antes de abrir el otro)
Main:     Greeting con hora + clima (habla mientras se abren las ventanas)
"""

from __future__ import annotations

import subprocess
import time
import threading

from herald.routines import Routine, RoutineStep
from herald.utils.windows import move_window_to_monitor

CREATE_NO_WINDOW = 0x08000000


def _open_spotify():
    """Open Spotify and play Highway to Hell, move to monitor 2."""
    subprocess.Popen(
        ["cmd", "/c", "start", "brave",
         "https://open.spotify.com/intl-es/track/2zYzyRzz6pRmhPzyfMEC8s"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, shell=False,
    )
    time.sleep(3)
    move_window_to_monitor("Spotify", 2)


def _open_dashboards():
    """Open both dashboards sequentially — same title so must move one before opening next."""
    # 1. Open Cyber Security
    subprocess.Popen(
        ["cmd", "/c", "start", "brave", "--new-window",
         "https://futurism.tailwinddashboard.com/dashboard/cyber-security.html"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, shell=False,
    )
    time.sleep(3)

    # 2. Move it to Monitor 1 BEFORE opening the second one
    move_window_to_monitor("Futurism", 1)
    time.sleep(0.5)

    # 3. Now open AI Creation — it will be the new "Futurism" window
    subprocess.Popen(
        ["cmd", "/c", "start", "brave", "--new-window",
         "https://futurism.tailwinddashboard.com/dashboard/ai-creation.html"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL, creationflags=CREATE_NO_WINDOW, shell=False,
    )
    time.sleep(3)

    # 4. Move the new window to Monitor 3
    #    The one on Monitor 1 is already there, so the "latest" Futurism window is the new one
    move_window_to_monitor("Futurism", 3)


ready_to_work_routine = Routine(
    name="ready_to_work",
    trigger_phrases=[
        "estás listo para trabajar",
        "estas listo para trabajar",
        "listo para trabajar",
        "estás listo",
        "estas listo",
    ],
    greeting="",
    steps=[
        RoutineStep(
            action="ready_to_work_execute",
            params={},
        ),
    ],
)
