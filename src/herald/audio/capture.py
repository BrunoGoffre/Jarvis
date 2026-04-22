"""Real-time audio capture with pre-buffer.

The audio capture runs 24/7 on a dedicated thread via sounddevice callbacks.
When not recording, it maintains a rolling 0.5s pre-buffer to capture speech
onset. CPU cost when idle: <0.1%.

Thread safety: Uses queue.SimpleQueue for the recording buffer (explicitly
thread-safe across CPython, PyPy, and free-threaded Python 3.13+). The
callback never acquires a lock on the hot path.
"""

from __future__ import annotations

import queue
import threading
from collections import deque

import numpy as np
import sounddevice as sd
import structlog

logger = structlog.get_logger()


class AudioCapture:
    """Continuous microphone capture with pre-buffering."""

    def __init__(
        self,
        sample_rate: int = 16000,
        device: int | str | None = None,
        blocksize: int = 512,
        pre_buffer_seconds: float = 0.5,
    ) -> None:
        self._sample_rate = sample_rate
        self._device = device
        self._blocksize = blocksize
        self._recording = False
        self._stream: sd.InputStream | None = None

        # Pre-buffer: keeps last 0.5s so we capture speech onset
        pre_buffer_blocks = max(1, int(pre_buffer_seconds * sample_rate / blocksize))
        self._pre_buffer: deque[np.ndarray] = deque(maxlen=pre_buffer_blocks)

        # Recording buffer: SimpleQueue (thread-safe, no lock needed in callback)
        self._record_buffer: queue.SimpleQueue[np.ndarray] = queue.SimpleQueue()

        # Lock for start/stop transitions only (not for the hot path)
        self._lock = threading.Lock()

    def start_stream(self) -> None:
        """Start the audio input stream (always-on, low CPU)."""
        actual_blocksize = self._blocksize

        # Verify WASAPI supports this blocksize (Windows-specific)
        try:
            dev_info = sd.query_devices(self._device, "input")
            min_latency = dev_info.get("default_low_input_latency", 0.01)
            min_samples = int(min_latency * self._sample_rate)
            if actual_blocksize < min_samples:
                actual_blocksize = max(1024, min_samples)
                logger.warning("audio.blocksize_fallback",
                               requested=self._blocksize,
                               actual=actual_blocksize,
                               reason="below WASAPI minimum latency")
        except Exception:
            pass  # Non-critical: proceed with requested blocksize

        self._blocksize = actual_blocksize
        self._stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self._blocksize,
            device=self._device,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()
        logger.info("audio.stream_started",
                     device=self._device,
                     rate=self._sample_rate,
                     blocksize=self._blocksize)

    def stop_stream(self) -> None:
        """Stop the audio input stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def start_recording(self) -> None:
        """Begin recording. Flushes pre-buffer to capture speech onset."""
        with self._lock:
            # Drain any stale data from the queue
            while not self._record_buffer.empty():
                try:
                    self._record_buffer.get_nowait()
                except queue.Empty:
                    break

            # Include pre-buffer so we don't miss the start of speech
            for chunk in self._pre_buffer:
                self._record_buffer.put_nowait(chunk)
            self._pre_buffer.clear()
            self._recording = True
        logger.debug("audio.recording_started")

    def stop_recording(self) -> np.ndarray:
        """Stop recording and return captured audio as float32 numpy array."""
        with self._lock:
            # 1. Stop writes FIRST
            self._recording = False

        # 2. Drain the queue (callback no longer writes because _recording=False)
        chunks: list[np.ndarray] = []
        while not self._record_buffer.empty():
            try:
                chunks.append(self._record_buffer.get_nowait())
            except queue.Empty:
                break

        logger.debug("audio.recording_stopped",
                     chunks=len(chunks),
                     samples=sum(len(c) for c in chunks) if chunks else 0)

        if not chunks:
            return np.array([], dtype=np.float32)
        audio = np.concatenate(chunks)
        return audio.flatten()

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: object,
        status: sd.CallbackFlags,
    ) -> None:
        """PortAudio callback — runs on a dedicated C thread. Must be fast.

        Uses SimpleQueue.put_nowait() which is thread-safe without locks.
        """
        if status:
            logger.warning("audio.callback_status", status=str(status))

        chunk = indata.copy()

        if self._recording:
            self._record_buffer.put_nowait(chunk)
        else:
            self._pre_buffer.append(chunk)

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def sample_rate(self) -> int:
        return self._sample_rate
