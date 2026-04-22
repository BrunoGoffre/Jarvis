"""Routine: Vamos a trabajar.

1. Abre Spotify y reproduce AC/DC - Highway to Hell → Monitor 2 (izquierda)
2. Abre VS Code → Monitor 1 (centro)
3. Abre Brave con noticias → Monitor 3 (derecha)
4. Dice la hora y el clima
"""

from herald.routines import Routine, RoutineStep

work_routine = Routine(
    name="work",
    trigger_phrases=[
        "vamos a trabajar",
        "hora de trabajar",
        "modo trabajo",
    ],
    greeting="Preparando todo para trabajar.",
    steps=[
        # 1. AC/DC Highway to Hell → Spotify
        RoutineStep(
            action="spotify_search",
            params={"query": "AC/DC Highway to Hell"},
            delay_after_s=2.0,
        ),

        # 1b. Move Spotify to Monitor 2 (izquierda)
        RoutineStep(
            action="move_window",
            params={"title": "Spotify", "monitor": 2},
            delay_after_s=0.5,
        ),

        # 2. Open VS Code
        RoutineStep(
            action="open_app",
            params={"app_name": "code"},
            delay_after_s=1.5,
        ),

        # 2b. Move VS Code to Monitor 1 (centro)
        RoutineStep(
            action="move_window",
            params={"title": "Visual Studio Code", "monitor": 1},
            delay_after_s=0.5,
        ),

        # 3. Open Brave with news
        RoutineStep(
            action="open_url",
            params={"url": "https://news.google.com/?hl=es-419&gl=AR", "browser": "brave"},
            delay_after_s=1.5,
        ),

        # 3b. Move Brave to Monitor 3 (derecha)
        RoutineStep(
            action="move_window",
            params={"title": "Brave", "monitor": 3},
            delay_after_s=0.5,
        ),

        # 4. Get time (spoken)
        RoutineStep(
            action="get_time",
            params={},
            delay_after_s=0.5,
        ),

        # 5. Get weather (spoken)
        RoutineStep(
            action="get_weather",
            params={"location": "Buenos Aires"},
        ),
    ],
)
