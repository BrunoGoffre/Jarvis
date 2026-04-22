"""Herald GUI — Dear PyGui window with animated sound waves.

States:
- IDLE: flat line, subtle breathing animation
- LISTENING: small pulse waves (wake word detected, recording)
- SPEAKING: real-time waveform from TTS audio output
- PROCESSING: spinning/loading animation
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque

import numpy as np

import structlog

logger = structlog.get_logger()

# GUI state constants
STATE_IDLE = "idle"
STATE_LISTENING = "listening"
STATE_PROCESSING = "processing"
STATE_SPEAKING = "speaking"


class HeraldGUI:
    """Herald visual interface with animated sound waves."""

    def __init__(self, width: int = 500, height: int = 300) -> None:
        self._width = width
        self._height = height
        self._state = STATE_IDLE
        self._running = False
        self._thread: threading.Thread | None = None

        # Audio waveform data for speaking animation
        self._waveform: deque[float] = deque(maxlen=200)
        self._waveform.extend([0.0] * 200)

        # Status text
        self._status_text = "Listening..."
        self._transcript_text = ""

        # Colors
        self._color_bg = (15, 15, 25)
        self._color_wave_idle = (40, 80, 120, 150)
        self._color_wave_listening = (0, 180, 255, 200)
        self._color_wave_speaking = (0, 255, 150, 230)
        self._color_wave_processing = (255, 180, 0, 180)
        self._color_text = (180, 200, 220)
        self._color_text_dim = (80, 100, 120)

    def start(self) -> None:
        """Start the GUI in a background thread."""
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True, name="herald-gui")
        self._thread.start()

    def stop(self) -> None:
        """Stop the GUI."""
        self._running = False

    def set_state(self, state: str) -> None:
        """Set the visual state: idle, listening, processing, speaking."""
        self._state = state

    def set_status(self, text: str) -> None:
        """Set the status text shown below the waveform."""
        self._status_text = text

    def set_transcript(self, text: str) -> None:
        """Set the transcript text (what the user said)."""
        self._transcript_text = text

    def feed_audio(self, audio_chunk: np.ndarray) -> None:
        """Feed audio data for the speaking waveform visualization."""
        # Downsample to ~200 points for display
        chunk = audio_chunk.flatten()
        if len(chunk) == 0:
            return

        # Take evenly spaced samples
        step = max(1, len(chunk) // 10)
        samples = chunk[::step][:10]

        for s in samples:
            self._waveform.append(float(s))

    def _run(self) -> None:
        """Main GUI thread — Dear PyGui render loop."""
        try:
            import dearpygui.dearpygui as dpg
        except ImportError:
            logger.warning("gui.dearpygui_not_installed", msg="pip install dearpygui")
            return

        dpg.create_context()

        # Window setup
        dpg.create_viewport(
            title="Herald",
            width=self._width,
            height=self._height,
            resizable=True,
            decorated=True,
            always_on_top=True,
            min_width=300,
            min_height=200,
        )

        # Dark theme with zero padding
        with dpg.theme() as global_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, self._color_bg)
                dpg.add_theme_color(dpg.mvThemeCol_TitleBg, (20, 20, 35))
                dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (30, 30, 50))
                dpg.add_theme_color(dpg.mvThemeCol_Text, self._color_text)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 8, 8)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 4, 4)

        dpg.bind_theme(global_theme)

        # Main window — fills viewport, set as primary
        with dpg.window(tag="primary"):

            # Title centered
            dpg.add_text("H E R A L D", tag="title_text")

            dpg.add_spacer(height=5)

            # Waveform canvas — resized dynamically each frame
            with dpg.drawlist(width=100, height=100, tag="waveform_canvas"):
                pass

            # Status text
            dpg.add_text("Listening...", tag="status_text", color=self._color_text_dim)

            # Transcript text
            dpg.add_text("", tag="transcript_text", color=self._color_text, wrap=400)

        dpg.set_primary_window("primary", True)

        dpg.setup_dearpygui()
        dpg.show_viewport()

        # Render loop
        frame = 0
        while dpg.is_dearpygui_running() and self._running:
            self._render_frame(dpg, frame)
            dpg.render_dearpygui_frame()
            frame += 1

        dpg.destroy_context()

    def _render_frame(self, dpg, frame: int) -> None:
        """Render one frame of animation."""
        # Get current viewport size
        vp_w = dpg.get_viewport_client_width()
        vp_h = dpg.get_viewport_client_height()

        # Canvas takes all space minus title (~25px) + status/transcript (~60px) + padding
        canvas_w = max(200, vp_w - 16)
        canvas_h = max(60, vp_h - 100)
        center_y = canvas_h / 2
        t = time.time()

        # Resize canvas to fill available space
        dpg.configure_item("waveform_canvas", width=canvas_w, height=canvas_h)
        dpg.configure_item("transcript_text", wrap=canvas_w - 10)

        # Clear canvas
        dpg.delete_item("waveform_canvas", children_only=True)

        # Draw center line (always visible, dim)
        dpg.draw_line(
            (0, center_y), (canvas_w, center_y),
            color=(30, 50, 70, 100), thickness=1,
            parent="waveform_canvas",
        )

        # Choose wave style based on state
        if self._state == STATE_SPEAKING:
            self._draw_speaking_waves(dpg, canvas_w, canvas_h, center_y, t)
        elif self._state == STATE_LISTENING:
            self._draw_listening_waves(dpg, canvas_w, canvas_h, center_y, t)
        elif self._state == STATE_PROCESSING:
            self._draw_processing_waves(dpg, canvas_w, canvas_h, center_y, t)
        else:
            self._draw_idle_waves(dpg, canvas_w, canvas_h, center_y, t)

        # Update text
        dpg.set_value("status_text", self._status_text)
        dpg.set_value("transcript_text", self._transcript_text)

        # Update status text color based on state
        color_map = {
            STATE_IDLE: self._color_text_dim,
            STATE_LISTENING: (0, 180, 255),
            STATE_PROCESSING: (255, 180, 0),
            STATE_SPEAKING: (0, 255, 150),
        }
        dpg.configure_item("status_text", color=color_map.get(self._state, self._color_text_dim))

    def _draw_idle_waves(self, dpg, w, h, cy, t):
        """Subtle breathing sine wave — Herald is resting."""
        points = []
        num_points = 100
        for i in range(num_points):
            x = i * w / num_points
            # Very subtle breathing wave
            amplitude = 3 + 2 * math.sin(t * 0.5)
            y = cy + amplitude * math.sin(i * 0.08 + t * 1.5)
            points.append((x, y))

        for i in range(len(points) - 1):
            alpha = int(80 + 40 * math.sin(t * 0.5))
            dpg.draw_line(
                points[i], points[i + 1],
                color=(40, 80, 120, alpha), thickness=2,
                parent="waveform_canvas",
            )

    def _draw_listening_waves(self, dpg, w, h, cy, t):
        """Pulsing waves — Herald is recording your voice."""
        for layer in range(3):
            points = []
            num_points = 120
            for i in range(num_points):
                x = i * w / num_points
                freq = 0.06 + layer * 0.02
                speed = 3.0 + layer * 0.5
                amplitude = 8 + 6 * math.sin(t * 2.0 + layer)
                y = cy + amplitude * math.sin(i * freq + t * speed)
                points.append((x, y))

            alpha = int(200 - layer * 50)
            color = (0, 150 + layer * 30, 255, alpha)
            for i in range(len(points) - 1):
                dpg.draw_line(
                    points[i], points[i + 1],
                    color=color, thickness=2 - layer * 0.5,
                    parent="waveform_canvas",
                )

    def _draw_speaking_waves(self, dpg, w, h, cy, t):
        """Real waveform from TTS audio — Herald is speaking."""
        waveform = list(self._waveform)
        num_points = len(waveform)
        if num_points < 2:
            return

        # Main waveform (green)
        points_top = []
        points_bot = []
        for i in range(num_points):
            x = i * w / num_points
            amp = abs(waveform[i]) * 120  # Scale amplitude
            amp = min(amp, 60)  # Clamp

            # Add some smoothing with sine modulation
            smooth = amp * (0.7 + 0.3 * math.sin(i * 0.1 + t * 5))

            points_top.append((x, cy - smooth))
            points_bot.append((x, cy + smooth))

        # Draw filled waveform (mirror top/bottom)
        for i in range(len(points_top) - 1):
            progress = i / num_points
            alpha = int(150 + 80 * progress)
            green = int(200 + 55 * math.sin(t * 3 + i * 0.05))
            green = min(255, green)

            # Top half
            dpg.draw_line(
                points_top[i], points_top[i + 1],
                color=(0, green, 150, alpha), thickness=2,
                parent="waveform_canvas",
            )
            # Bottom half (mirror)
            dpg.draw_line(
                points_bot[i], points_bot[i + 1],
                color=(0, green, 150, alpha), thickness=2,
                parent="waveform_canvas",
            )

        # Glow center line
        dpg.draw_line(
            (0, cy), (w, cy),
            color=(0, 255, 150, 60), thickness=1,
            parent="waveform_canvas",
        )

    def _draw_processing_waves(self, dpg, w, h, cy, t):
        """Bouncing dots — Herald is thinking."""
        num_dots = 5
        spacing = w / (num_dots + 1)

        for i in range(num_dots):
            x = spacing * (i + 1)
            bounce = 15 * abs(math.sin(t * 3 + i * 0.8))
            y = cy - bounce

            radius = 4 + 2 * math.sin(t * 2 + i)
            alpha = int(180 + 70 * math.sin(t * 2 + i))

            dpg.draw_circle(
                (x, y), radius,
                color=(255, 180, 0, alpha),
                fill=(255, 180, 0, alpha // 2),
                parent="waveform_canvas",
            )
