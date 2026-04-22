"""Voice Activity Detection — Silero VAD (primary) with energy-based fallback.

Uses the official silero-vad package (PyTorch JIT model) which handles
all input/output format details correctly. Falls back to energy-based
detection if silero-vad is not installed.
"""

from __future__ import annotations

import numpy as np
import structlog

from herald.config import VadConfig

logger = structlog.get_logger()


class VoiceActivityDetector:
    """Detects when the user stops speaking."""

    def __init__(
        self,
        config: VadConfig | None = None,
        silence_threshold: float = 0.01,
        silence_duration_ms: int = 700,
        sample_rate: int = 16000,
    ) -> None:
        if config is not None:
            self._engine = config.engine
            self._threshold = config.threshold
            self._min_silence_ms = config.min_silence_duration_ms
            self._min_speech_ms = config.min_speech_duration_ms
        else:
            self._engine = "energy"
            self._threshold = silence_threshold
            self._min_silence_ms = silence_duration_ms
            self._min_speech_ms = 250

        self._sample_rate = sample_rate
        self._silence_samples = int(self._min_silence_ms * sample_rate / 1000)
        self._min_speech_samples = int(self._min_speech_ms * sample_rate / 1000)

        self._silent_count = 0
        self._speech_count = 0
        self._has_speech = False

        # Silero model
        self._silero_model = None
        self._silero_available = False
        self._last_prob = 0.0
        self._max_prob = 0.0
        self._dbg_count = 0

        if self._engine == "silero":
            self._try_load_silero()

    def _try_load_silero(self) -> None:
        try:
            from silero_vad import load_silero_vad
            self._silero_model = load_silero_vad(onnx=False)
            self._silero_available = True
            logger.info("vad.silero_loaded", threshold=self._threshold)
        except ImportError:
            logger.warning("vad.silero_not_installed", msg="pip install silero-vad")
            self._engine = "energy"
        except Exception as e:
            logger.warning("vad.silero_error", error=str(e))
            self._engine = "energy"

    def load(self) -> None:
        if self._engine == "silero" and not self._silero_available:
            self._try_load_silero()

    def feed(self, audio_chunk: np.ndarray) -> bool:
        if self._engine == "silero" and self._silero_available:
            return self._feed_silero(audio_chunk)
        return self._feed_energy(audio_chunk)

    def is_speech(self, audio_chunk: np.ndarray) -> float:
        return self._last_prob

    def reset(self) -> None:
        self._silent_count = 0
        self._speech_count = 0
        self._has_speech = False
        self._last_prob = 0.0
        self._max_prob = 0.0
        self._dbg_count = 0
        if self._silero_available and self._silero_model is not None:
            self._silero_model.reset_states()

    # --- Silero ---

    def _feed_silero(self, audio_chunk: np.ndarray) -> bool:
        import torch

        # Convert numpy float32 → torch tensor
        chunk = audio_chunk.astype(np.float32).flatten()
        tensor = torch.from_numpy(chunk)

        # Run inference — the package handles chunk size, state, everything
        prob = self._silero_model(tensor, self._sample_rate).item()
        self._last_prob = prob

        if prob > self._max_prob:
            self._max_prob = prob

        # Update speech/silence tracking
        if prob > self._threshold:
            self._speech_count += len(chunk)
            self._silent_count = 0
            if self._speech_count >= self._min_speech_samples:
                self._has_speech = True
        else:
            self._silent_count += len(chunk)

        # Debug every ~500ms
        self._dbg_count += 1
        if self._dbg_count % 15 == 0:
            tag = "SPEECH" if prob > self._threshold else "quiet"
            print(f"    [VAD] p={prob:.3f} ({tag}) max={self._max_prob:.3f} "
                  f"speech={self._has_speech} sil={self._silent_count}/{self._silence_samples}")

        return self._has_speech and self._silent_count >= self._silence_samples

    # --- Energy fallback ---

    def _feed_energy(self, audio_chunk: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2)))
        if rms > self._threshold:
            self._has_speech = True
            self._silent_count = 0
        else:
            self._silent_count += len(audio_chunk)
        return self._has_speech and self._silent_count >= self._silence_samples


SilenceDetector = VoiceActivityDetector
