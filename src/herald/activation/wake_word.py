"""Wake word detection via OpenWakeWord.

Runs continuously on the audio stream, detecting the wake word
with minimal CPU usage (~2-5%). Currently uses built-in "hey jarvis"
model until a custom "Hey Biwen" model is trained.
"""

from __future__ import annotations

import numpy as np
import structlog

logger = structlog.get_logger()

# Suppress openwakeword download messages
import logging
logging.getLogger("openwakeword").setLevel(logging.WARNING)


class WakeWordDetector:
    """Detects wake words in audio stream using OpenWakeWord."""

    def __init__(
        self,
        model_name: str = "hey_jarvis_v0.1",
        threshold: float = 0.5,
    ) -> None:
        self._model_name = model_name
        self._threshold = threshold
        self._model = None
        self._active = True

    def load(self) -> None:
        """Load the wake word model."""
        import openwakeword
        from openwakeword.model import Model

        # Download default models if needed
        openwakeword.utils.download_models()

        self._model = Model(
            wakeword_models=[self._model_name],
            inference_framework="onnx",
        )
        logger.info("wake_word.loaded", model=self._model_name)

    def detect(self, audio_chunk: np.ndarray) -> bool:
        """Feed audio chunk and check for wake word.

        Args:
            audio_chunk: int16 numpy array, 16kHz mono

        Returns:
            True if wake word detected above threshold
        """
        if self._model is None or not self._active:
            return False

        # OpenWakeWord expects int16 audio
        if audio_chunk.dtype == np.float32:
            audio_chunk = (audio_chunk * 32767).astype(np.int16)

        # Feed audio to model
        prediction = self._model.predict(audio_chunk)

        # Check if any wake word exceeds threshold
        for key, score in prediction.items():
            if score > self._threshold:
                logger.info("wake_word.detected", model=key, score=round(score, 3))
                self._model.reset()
                return True

        return False

    def pause(self) -> None:
        """Pause detection (during recording/processing to save CPU)."""
        self._active = False

    def resume(self) -> None:
        """Resume detection."""
        self._active = True

    def reset(self) -> None:
        """Reset internal state after detection."""
        if self._model is not None:
            self._model.reset()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
