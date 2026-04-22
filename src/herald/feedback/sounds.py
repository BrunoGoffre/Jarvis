"""Sound feedback — instant audio cues via sounddevice.

Pre-generated tones for instant playback (<50ms to start).
No TTS engine initialization, no COM, no latency.
"""

from __future__ import annotations

import threading

import numpy as np
import sounddevice as sd

_SAMPLE_RATE = 44100


def _generate_tone(frequency: float, duration: float, volume: float = 0.3) -> np.ndarray:
    """Generate a sine wave tone with fade-out."""
    t = np.linspace(0, duration, int(_SAMPLE_RATE * duration), endpoint=False)
    tone = (volume * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
    # Fade out last 20ms to avoid click
    fade_len = int(0.02 * _SAMPLE_RATE)
    if fade_len < len(tone):
        tone[-fade_len:] *= np.linspace(1.0, 0.0, fade_len).astype(np.float32)
    return tone


# Pre-generate all sounds at module load (instant, no cost at runtime)
_CHIME_LISTENING = np.concatenate([
    _generate_tone(880, 0.1, 0.25),
    _generate_tone(1100, 0.12, 0.3),
])

_CHIME_SUCCESS = np.concatenate([
    _generate_tone(800, 0.08, 0.2),
    _generate_tone(1000, 0.08, 0.2),
    _generate_tone(1200, 0.12, 0.25),
])

_TONE_ERROR = np.concatenate([
    _generate_tone(400, 0.15, 0.25),
    _generate_tone(300, 0.2, 0.25),
])

_TONE_THINKING = _generate_tone(660, 0.15, 0.2)


def _play_nonblocking(audio: np.ndarray) -> None:
    """Play audio without blocking the caller."""
    def _run():
        try:
            sd.play(audio, samplerate=_SAMPLE_RATE, blocking=True)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


def play_listening() -> None:
    """Short ascending chime — Herald is listening. <50ms to start."""
    _play_nonblocking(_CHIME_LISTENING)


def play_success() -> None:
    """Success chime."""
    _play_nonblocking(_CHIME_SUCCESS)


def play_error() -> None:
    """Error tone."""
    _play_nonblocking(_TONE_ERROR)


def play_thinking() -> None:
    """Thinking tone — models still loading."""
    _play_nonblocking(_TONE_THINKING)


def play_recording_start() -> None:
    pass


def play_recording_end() -> None:
    pass


def play_confirm() -> None:
    play_listening()
