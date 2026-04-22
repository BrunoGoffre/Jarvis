"""Speech-to-Text — supports faster-whisper (preferred) or pywhispercpp.

Performance optimizations:
- faster-whisper with CTranslate2 (~4x faster than pywhispercpp on CPU)
- int8 quantization for maximum CPU speed
- beam_size=1 (greedy decoding)
- vad_filter=True (trim silence before transcription)
- condition_on_previous_text=False (no cross-segment conditioning)
- word_timestamps=False (skip timestamp computation)
- Language always forced from config (skip auto-detection ~100-200ms)
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

import numpy as np
import structlog

from herald.config import SttConfig

logger = structlog.get_logger()


@contextlib.contextmanager
def _suppress_stderr():
    """Temporarily redirect stderr to devnull to suppress C++ library output."""
    old_stderr = sys.stderr
    try:
        sys.stderr = open(os.devnull, "w")
        yield
    finally:
        sys.stderr.close()
        sys.stderr = old_stderr


class SpeechToText:
    """Whisper STT wrapper with lazy loading for resource optimization.

    Uses faster-whisper (CTranslate2) if available — ~4x faster than
    pywhispercpp on CPU. Falls back to pywhispercpp if not installed.
    """

    def __init__(self, config: SttConfig) -> None:
        self._config = config
        self._model = None
        self._backend: str = ""

    def load(self) -> None:
        """Load the Whisper model into memory."""
        if self._model is not None:
            return

        # Try faster-whisper first (much faster on CPU)
        try:
            from faster_whisper import WhisperModel

            model_size = self._config.model  # e.g. "small", "base.en"
            with _suppress_stderr():
                self._model = WhisperModel(
                    model_size,
                    device="cpu",
                    compute_type="int8",  # Quantized — fastest on CPU
                    cpu_threads=self._config.n_threads,
                )
            self._backend = "faster-whisper"
            logger.info("stt.loaded", backend="faster-whisper", model=model_size,
                        threads=self._config.n_threads)
            return
        except ImportError:
            pass

        # Fallback to pywhispercpp
        from pywhispercpp.model import Model as PyWhisperModel

        model_path = self._config.resolve_model_path()
        with _suppress_stderr():
            if not model_path.exists():
                self._model = PyWhisperModel(
                    self._config.model,
                    n_threads=self._config.n_threads,
                    print_progress=False,
                )
            else:
                self._model = PyWhisperModel(
                    str(model_path),
                    n_threads=self._config.n_threads,
                    print_progress=False,
                )
        self._backend = "pywhispercpp"
        logger.info("stt.loaded", backend="pywhispercpp")

    def unload(self) -> None:
        """Unload model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._backend = ""

    def transcribe(self, audio: np.ndarray, language: str = "") -> str:
        """Transcribe audio buffer to text."""
        if self._model is None:
            raise RuntimeError("Whisper model not loaded. Call load() first.")

        if self._backend == "faster-whisper":
            return self._transcribe_faster(audio, language)
        else:
            return self._transcribe_pywhisper(audio, language)

    def _transcribe_faster(self, audio: np.ndarray, language: str) -> str:
        """Transcribe using faster-whisper (CTranslate2).

        Optimized settings for minimum latency:
        - beam_size=1: greedy decoding (fastest)
        - vad_filter=True: trim silence (less audio to process)
        - condition_on_previous_text=False: no cross-segment dependency
        - word_timestamps=False: skip timestamp computation (~10% saving)
        """
        kwargs: dict = {
            "beam_size": 1,
            "vad_filter": True,
            "condition_on_previous_text": False,
            "word_timestamps": False,
        }
        if language:
            kwargs["language"] = language

        segments, _ = self._model.transcribe(audio, **kwargs)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text

    def _transcribe_pywhisper(self, audio: np.ndarray, language: str) -> str:
        """Transcribe using pywhispercpp."""
        kwargs = {}
        if language:
            kwargs["language"] = language

        with _suppress_stderr():
            segments = self._model.transcribe(audio, **kwargs)

        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def backend(self) -> str:
        return self._backend
