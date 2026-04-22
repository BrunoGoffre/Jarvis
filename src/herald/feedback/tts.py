"""Text-to-Speech — edge-tts (Microsoft Neural voices, free) with Piper fallback.

Fallback chain: edge-tts (cloud, natural) → Piper (local, robotic) → print-only.

edge-tts uses Microsoft Edge's neural TTS — same quality as Azure, completely free,
no API key, no signup, no credit card.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import io
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from queue import Queue
from typing import Literal

import numpy as np
import sounddevice as sd
import structlog

logger = structlog.get_logger()

_SENTINEL = object()


class TTSQueue:
    """Thread-safe FIFO queue for TTS utterances."""

    def __init__(self, engine: TTSEngine) -> None:
        self._engine = engine
        self._queue: Queue[str | object] = Queue()
        self._worker = threading.Thread(target=self._run, daemon=True, name="tts-worker")
        self._worker.start()

    def put(self, text: str) -> None:
        self._queue.put(text)

    def put_and_wait(self, text: str) -> None:
        self._queue.put(text)
        self._queue.join()

    def stop(self) -> None:
        self._queue.put(_SENTINEL)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _SENTINEL:
                self._queue.task_done()
                break
            try:
                self._engine._speak_blocking(str(item))
            except Exception as e:
                logger.warning("tts.queue_error", error=str(e))
            finally:
                self._queue.task_done()


class TTSEngine:
    """Unified TTS: edge-tts → Piper → pyttsx3 → none."""

    def __init__(
        self,
        engine: Literal["edge", "piper", "pyttsx3", "none"] = "edge",
        edge_voice: str = "es-ES-AlvaroNeural",
        piper_model: str = "",
        piper_binary_path: str = "",
        rate: float = 1.0,
        language: str = "es",
    ) -> None:
        self._backend: Literal["edge", "piper_api", "piper_cli", "pyttsx3", "none"] = "none"
        self._edge_voice = edge_voice
        self._piper_voice = None
        self._piper_sample_rate = 22050
        self._piper_binary: str | None = None
        self._piper_model_path = piper_model
        self._rate = rate
        self._language = language
        self._cache_dir = Path.home() / ".herald" / "cache" / "tts"
        self._cache: dict[str, tuple[np.ndarray, int]] = {}
        self._piper_process: subprocess.Popen[bytes] | None = None
        self._audio_callback = None  # Optional: called with audio chunks during playback

        # Try engines in order
        if engine == "edge":
            self._try_init_edge()
        if self._backend == "none" and engine in ("edge", "piper"):
            self._try_init_piper_api(piper_model)
        if self._backend == "none" and engine in ("edge", "piper"):
            self._try_init_piper_cli(piper_binary_path, piper_model)
        if self._backend == "none" and engine in ("edge", "piper", "pyttsx3"):
            self._try_init_pyttsx3()
        if self._backend == "none":
            logger.warning("tts.no_engine")

        self._queue = TTSQueue(self)
        atexit.register(self.stop)

    def _try_init_edge(self) -> None:
        """Check if edge-tts is available."""
        try:
            import edge_tts  # noqa: F401
            self._backend = "edge"
            logger.info("tts.edge_ready", voice=self._edge_voice)
        except ImportError:
            logger.info("tts.edge_not_installed", msg="pip install edge-tts")

    def _try_init_piper_api(self, model_path: str) -> None:
        try:
            from piper import PiperVoice
            resolved = model_path
            if not resolved:
                models_dir = Path(__file__).resolve().parent.parent.parent.parent / "models" / "piper"
                onnx_files = list(models_dir.glob("*.onnx")) if models_dir.exists() else []
                if not onnx_files:
                    return
                resolved = str(onnx_files[0])
            self._piper_voice = PiperVoice.load(resolved)
            self._piper_sample_rate = self._piper_voice.config.sample_rate
            self._backend = "piper_api"
            logger.info("tts.piper_api_ready", model=resolved)
        except ImportError:
            pass
        except Exception as e:
            logger.warning("tts.piper_api_failed", error=str(e))

    def _try_init_piper_cli(self, binary_path: str, model_path: str) -> None:
        piper_bin = binary_path or shutil.which("piper")
        if piper_bin is None and sys.platform == "win32":
            venv_bin = Path(sys.prefix) / "Scripts" / "piper.exe"
            if venv_bin.exists():
                piper_bin = str(venv_bin)
        if piper_bin is None:
            return
        self._piper_binary = piper_bin
        self._piper_model_path = model_path
        self._backend = "piper_cli"
        logger.info("tts.piper_cli_ready")

    def _try_init_pyttsx3(self) -> None:
        try:
            import pyttsx3  # noqa: F401
            self._backend = "pyttsx3"
            logger.info("tts.pyttsx3_ready")
        except ImportError:
            pass

    # --- Public API ---

    def speak(self, text: str) -> None:
        """Speak text. Non-blocking (queued)."""
        print(f"  [VOZ] {text}")
        self._queue.put(text)

    def speak_and_wait(self, text: str) -> None:
        """Speak text and block until finished."""
        print(f"  [VOZ] {text}")
        self._queue.put_and_wait(text)

    def set_audio_callback(self, callback) -> None:
        """Set a callback that receives audio chunks during playback.

        Used by the GUI to visualize the waveform while Herald speaks.
        Callback signature: callback(audio_chunk: np.ndarray)
        """
        self._audio_callback = callback

    def _play_audio(self, audio: np.ndarray, sr: int) -> None:
        """Play audio and feed chunks to the visualization callback in real-time."""
        if self._audio_callback is None:
            sd.play(audio, samplerate=sr, blocking=True)
            return

        # Play with real-time callback feeding using sounddevice's OutputStream
        chunk_size = sr // 30  # ~33ms chunks for smooth visualization
        position = 0

        def _output_callback(outdata, frames, time_info, status):
            nonlocal position
            end = position + frames
            if end <= len(audio):
                outdata[:, 0] = audio[position:end]
                self._audio_callback(audio[position:end])
            elif position < len(audio):
                remaining = len(audio) - position
                outdata[:remaining, 0] = audio[position:]
                outdata[remaining:, 0] = 0.0
                self._audio_callback(audio[position:])
            else:
                outdata[:, 0] = 0.0
            position = end

        try:
            with sd.OutputStream(
                samplerate=sr, channels=1, dtype="float32",
                blocksize=chunk_size, callback=_output_callback,
            ):
                # Wait until all audio has been played
                import time as _time
                duration = len(audio) / sr
                _time.sleep(duration + 0.1)
        except Exception:
            # Fallback to simple play
            sd.play(audio, samplerate=sr, blocking=True)

        # Signal end
        self._audio_callback(np.zeros(100, dtype=np.float32))

    def precache(self, phrases: list[str]) -> None:
        """Pre-synthesize common phrases for instant playback."""
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        for phrase in phrases:
            cache_key = hashlib.md5(phrase.encode()).hexdigest()
            cache_file = self._cache_dir / f"{cache_key}.wav"
            if cache_file.exists():
                try:
                    audio, sr = self._load_wav(cache_file)
                    self._cache[phrase] = (audio, sr)
                    continue
                except Exception:
                    cache_file.unlink(missing_ok=True)
            try:
                audio, sr = self._synthesize(phrase)
                if audio is not None and len(audio) > 0:
                    self._save_wav(cache_file, audio, sr)
                    self._cache[phrase] = (audio, sr)
            except Exception as e:
                logger.debug("tts.precache_failed", phrase=phrase, error=str(e))
        if self._cache:
            logger.info("tts.precached", count=len(self._cache))

    def stop(self) -> None:
        if self._piper_process is not None:
            try:
                self._piper_process.terminate()
            except Exception:
                pass
            self._piper_process = None

    # --- Internal ---

    def _speak_blocking(self, text: str) -> None:
        """Speak text, blocking until complete."""
        if text in self._cache:
            audio, sr = self._cache[text]
            self._play_audio(audio, sr)
            return

        if self._backend == "edge":
            try:
                self._speak_edge(text)
                return
            except Exception as e:
                logger.warning("tts.edge_error", error=str(e))
                # Fallback to local
                if self._piper_voice is not None:
                    self._speak_piper_api(text)
                    return

        if self._backend == "piper_api":
            self._speak_piper_api(text)
        elif self._backend == "piper_cli":
            self._speak_piper_cli(text)
        elif self._backend == "pyttsx3":
            self._speak_pyttsx3(text)

    def _synthesize(self, text: str) -> tuple[np.ndarray | None, int]:
        if self._backend == "edge":
            return self._synthesize_edge(text)
        if self._backend == "piper_api":
            return self._synthesize_piper_api(text)
        if self._backend == "piper_cli":
            return self._synthesize_piper_cli(text)
        return None, 22050

    # --- edge-tts ---

    def _synthesize_edge(self, text: str) -> tuple[np.ndarray | None, int]:
        """Synthesize via edge-tts. Returns PCM audio."""
        import edge_tts

        async def _generate() -> bytes:
            communicate = edge_tts.Communicate(text, self._edge_voice)
            mp3_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_data += chunk["data"]
            return mp3_data

        # Run async in a new event loop (we're on the TTS worker thread)
        loop = asyncio.new_event_loop()
        try:
            mp3_data = loop.run_until_complete(_generate())
        finally:
            loop.close()

        if not mp3_data:
            return None, 24000

        # Decode MP3 to PCM using ffmpeg (or mpg123)
        audio, sr = self._decode_mp3(mp3_data)
        return audio, sr

    def _speak_edge(self, text: str) -> None:
        audio, sr = self._synthesize_edge(text)
        if audio is not None and len(audio) > 0:
            self._play_audio(audio, sr)

    @staticmethod
    def _decode_mp3(mp3_data: bytes) -> tuple[np.ndarray | None, int]:
        """Decode MP3 bytes to float32 PCM array using miniaudio."""
        try:
            import miniaudio
            decoded = miniaudio.decode(mp3_data, nchannels=1, sample_rate=24000,
                                       output_format=miniaudio.SampleFormat.SIGNED16)
            audio = np.frombuffer(decoded.samples, dtype=np.int16).astype(np.float32) / 32767.0
            return audio, 24000
        except ImportError:
            logger.warning("tts.miniaudio_not_found", msg="pip install miniaudio")
        except Exception as e:
            logger.warning("tts.mp3_decode_error", error=str(e))
        return None, 24000

    # --- Piper ---

    def _synthesize_piper_api(self, text: str) -> tuple[np.ndarray | None, int]:
        if self._piper_voice is None:
            return None, 22050
        audio_chunks = []
        for chunk in self._piper_voice.synthesize(text):
            audio_chunks.append(chunk.audio_float_array)
        if not audio_chunks:
            return None, self._piper_sample_rate
        return np.concatenate(audio_chunks), self._piper_sample_rate

    def _synthesize_piper_cli(self, text: str) -> tuple[np.ndarray | None, int]:
        cmd = [self._piper_binary]
        if self._piper_model_path:
            cmd.extend(["--model", self._piper_model_path])
        cmd.append("--output-raw")
        creationflags = 0x08000000 if sys.platform == "win32" else 0
        try:
            self._piper_process = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, creationflags=creationflags,
            )
            stdout, _ = self._piper_process.communicate(input=text.encode("utf-8"), timeout=10)
            self._piper_process = None
            if stdout:
                audio = np.frombuffer(stdout, dtype=np.int16).astype(np.float32) / 32768.0
                return audio, 22050
        except subprocess.TimeoutExpired:
            if self._piper_process:
                self._piper_process.terminate()
                self._piper_process = None
        except Exception as e:
            logger.warning("tts.piper_cli_error", error=str(e))
            self._piper_process = None
        return None, 22050

    def _speak_piper_api(self, text: str) -> None:
        audio, sr = self._synthesize_piper_api(text)
        if audio is not None and len(audio) > 0:
            self._play_audio(audio, sr)

    def _speak_piper_cli(self, text: str) -> None:
        audio, sr = self._synthesize_piper_cli(text)
        if audio is not None and len(audio) > 0:
            self._play_audio(audio, sr)

    # --- pyttsx3 ---

    def _speak_pyttsx3(self, text: str) -> None:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", int(165 * self._rate))
        voices = engine.getProperty("voices")
        for voice in voices:
            if "helena" in voice.name.lower():
                engine.setProperty("voice", voice.id)
                break
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    # --- WAV cache ---

    @staticmethod
    def _load_wav(path: Path) -> tuple[np.ndarray, int]:
        with wave.open(str(path), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            if not frames:
                raise ValueError("Empty WAV")
            return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0, sr

    @staticmethod
    def _save_wav(path: Path, audio: np.ndarray, sample_rate: int = 24000) -> None:
        int16_audio = (audio * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(int16_audio.tobytes())


# ---------------------------------------------------------------------------
# Singleton + module-level wrappers
# ---------------------------------------------------------------------------

_engine: TTSEngine | None = None


def init_tts(
    engine: Literal["edge", "piper", "pyttsx3", "none"] = "edge",
    edge_voice: str = "es-ES-AlvaroNeural",
    piper_model: str = "",
    piper_binary_path: str = "",
    rate: float = 1.0,
    language: str = "es",
    **kwargs,
) -> TTSEngine:
    """Initialize the global TTS engine."""
    global _engine
    _engine = TTSEngine(
        engine=engine, edge_voice=edge_voice, piper_model=piper_model,
        piper_binary_path=piper_binary_path, rate=rate, language=language,
    )
    return _engine


def get_tts() -> TTSEngine:
    global _engine
    if _engine is None:
        _engine = TTSEngine(engine="edge")
    return _engine


def speak(text: str) -> None:
    get_tts().speak(text)


def speak_and_wait(text: str) -> None:
    get_tts().speak_and_wait(text)
