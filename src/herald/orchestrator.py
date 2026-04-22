"""Main pipeline orchestrator — coordinates all Herald components.

Performance-optimized pipeline:
1. Always-warm models (no cold start)
2. Regex fast-path for simple commands (< 10ms, no LLM)
3. GBNF grammar-constrained LLM for complex commands
4. TTSQueue for ordered, non-blocking speech output
"""

from __future__ import annotations

import asyncio
import gc
import sys
import time
from enum import Enum, auto
from pathlib import Path

import structlog

from herald.actions.executor import ActionExecutor
from herald.actions.permission import PermissionGate
from herald.actions.registry import PluginRegistry
from herald.audio.capture import AudioCapture
from herald.audio.vad import VoiceActivityDetector
from herald.config import HeraldConfig
from herald.feedback.manager import FeedbackManager
from herald.feedback.tts import get_tts, init_tts
from herald.intent.fast_path import try_fast_path
from herald.intent.parser import IntentParser

logger = structlog.get_logger()


class State(Enum):
    IDLE = auto()
    ACTIVATED = auto()
    RECORDING = auto()
    TRANSCRIBING = auto()
    PARSING = auto()
    EXECUTING = auto()
    # WARM removed — models are always loaded when preload_on_startup=True


class Orchestrator:
    """Coordinates the Herald voice intelligence pipeline."""

    def __init__(self, config: HeraldConfig) -> None:
        self.config = config
        self.state = State.IDLE
        self._running = False

        # Audio — parse device
        raw_device = config.audio.input_device
        if raw_device == "default":
            device = None
        elif raw_device.isdigit():
            device = int(raw_device)
        else:
            device = raw_device
        self._audio = AudioCapture(
            sample_rate=config.audio.sample_rate,
            device=device,
            blocksize=config.audio.blocksize,
        )

        # VAD
        self._vad = VoiceActivityDetector(config=config.vad, sample_rate=config.audio.sample_rate)

        # STT (lazy-loaded or preloaded based on config)
        from herald.stt.whisper import SpeechToText
        self._stt = SpeechToText(config.stt)

        # LLM intent parser
        self._intent = IntentParser(config.llm)

        # Actions
        self._registry = PluginRegistry()
        self._permission = PermissionGate(
            extra_confirm_actions=config.permissions.confirm,
        )
        self._executor = ActionExecutor(self._registry)
        self._awaiting_confirmation = None

        # Feedback
        self._feedback = FeedbackManager()

        # TTS — initialize engine based on config
        self._tts = init_tts(
            engine=config.tts.engine,
            piper_model=config.tts.piper_model,
            piper_binary_path=config.tts.piper_binary_path,
            rate=config.tts.rate,
            language=config.general.language,
        )

    async def run(self) -> None:
        """Start Herald and enter the main event loop."""
        self._running = True
        self._set_process_priority()

        # Discover plugins
        project_root = Path(__file__).resolve().parent.parent.parent
        self._registry.discover(project_root / "plugins")
        logger.info("herald.plugins", count=self._registry.count,
                     actions=self._registry.list_actions())

        # Set LLM actions schema + GBNF grammar
        self._intent.set_actions_schema(self._registry.build_actions_schema())
        if self.config.llm.use_grammar:
            self._intent.update_grammar(self._registry.list_actions())

        # Preload models if configured (blocks until ready)
        if self.config.resources.preload_on_startup:
            await self._preload_models()

        # Precache TTS phrases
        self._tts.precache(self.config.tts.precached_phrases)

        # Start audio stream
        self._audio.start_stream()

        self.state = State.IDLE
        logger.info("herald.ready")
        print("[Herald] Ready. Listening...")

        while self._running:
            try:
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                break

    async def _preload_models(self) -> None:
        """Load all ML models at startup. Blocks until complete or timeout."""
        timeout = self.config.resources.startup_timeout_s
        start = time.time()

        print("[Herald] Loading models...")
        loop = asyncio.get_event_loop()

        try:
            # Load STT
            print("  [1/2] Loading STT model...")
            await asyncio.wait_for(
                loop.run_in_executor(None, self._stt.load),
                timeout=timeout,
            )
            stt_time = time.time() - start
            print(f"  [1/2] STT loaded ({stt_time:.1f}s)")

            # Load LLM
            remaining = max(5.0, timeout - (time.time() - start))
            print("  [2/2] Loading LLM model...")
            await asyncio.wait_for(
                loop.run_in_executor(None, self._intent.load),
                timeout=remaining,
            )
            total_time = time.time() - start
            print(f"  [2/2] LLM loaded ({total_time:.1f}s total)")

        except asyncio.TimeoutError:
            elapsed = time.time() - start
            logger.error("herald.preload_timeout", elapsed_s=round(elapsed))
            print(f"[Herald] WARNING: Model loading timed out after {elapsed:.0f}s")
            print("[Herald] Running in degraded mode — some commands may not work")
            from herald.feedback.tts import speak
            speak("Modelo no disponible. Verifica la instalacion.")

        except Exception as e:
            logger.error("herald.preload_error", error=str(e))
            print(f"[Herald] WARNING: Failed to load models: {e}")
            print("[Herald] Running in degraded mode")

    async def activate(self) -> None:
        """Activate Herald — start recording."""
        if self.state != State.IDLE:
            return

        self.state = State.ACTIVATED

        # Play listening chime
        self._feedback.on_wake_word()

        # Start recording immediately
        self._audio.start_recording()
        self._vad.reset()
        self.state = State.RECORDING
        self._feedback.on_recording_start()
        logger.info("herald.recording")

    async def stop_recording_and_process(self) -> None:
        """Stop recording, transcribe, parse intent, and execute."""
        if self.state != State.RECORDING:
            return

        self._feedback.on_recording_end()
        audio = self._audio.stop_recording()

        if len(audio) < 1600:  # Less than 0.1s of audio
            logger.info("herald.no_audio")
            self.state = State.IDLE
            return

        # --- Timing instrumentation ---
        t_start = time.perf_counter()

        # Transcribe
        self.state = State.TRANSCRIBING
        logger.info("herald.transcribing")
        language = self.config.general.language
        transcript = await asyncio.to_thread(self._stt.transcribe, audio, language)
        t_stt = time.perf_counter()
        stt_ms = round((t_stt - t_start) * 1000)
        logger.info("herald.transcribed", text=transcript, time_ms=stt_ms)

        if not transcript.strip():
            logger.info("herald.empty_transcript")
            self.state = State.IDLE
            return

        print(f"  [STT] \"{transcript}\" ({stt_ms}ms)")

        # Parse intent — fast-path first, then LLM
        self.state = State.PARSING
        intent = None

        if self.config.llm.use_fast_path:
            intent = try_fast_path(transcript)
            if intent is not None:
                t_intent = time.perf_counter()
                intent_ms = round((t_intent - t_stt) * 1000)
                print(f"  [FAST] {intent.action} {intent.params} ({intent_ms}ms)")

        if intent is None:
            if not self._intent.is_loaded:
                from herald.feedback.tts import speak_and_wait
                speak_and_wait("Modelo de lenguaje no disponible")
                self.state = State.IDLE
                return
            intent = await asyncio.to_thread(self._intent.parse, transcript)
            t_intent = time.perf_counter()
            intent_ms = round((t_intent - t_stt) * 1000)
            print(f"  [LLM] {intent.action} {intent.params} ({intent_ms}ms)")

        if intent.action == "unknown":
            from herald.feedback.tts import speak_and_wait
            speak_and_wait(f"No entendi el comando: {transcript}")
            self.state = State.IDLE
            return

        # Permission check
        perm = self._permission.check(intent)
        if not perm.allowed:
            print(f"  [BLOCKED] {perm.reason}")
            from herald.feedback.tts import speak_and_wait
            speak_and_wait(f"Accion bloqueada: {perm.reason}")
            self.state = State.IDLE
            return

        if perm.needs_confirmation:
            print(f"  [CONFIRM?] {perm.reason}")
            from herald.feedback.tts import speak_and_wait
            speak_and_wait(f"Esta accion requiere confirmacion: {intent.action}. Confirmas?")
            self._awaiting_confirmation = intent
            self.state = State.IDLE
            return

        # Execute
        await self._execute_intent(intent)

        # Log total latency
        t_end = time.perf_counter()
        total_ms = round((t_end - t_start) * 1000)
        logger.info("herald.latency",
                     stt_ms=stt_ms,
                     intent_ms=intent_ms,
                     total_ms=total_ms)

        self.state = State.IDLE

    async def _execute_intent(self, intent: "ParsedIntent") -> None:
        """Execute a validated intent and provide feedback."""
        self.state = State.EXECUTING
        result = await self._executor.execute(intent)
        print(f"  [EXEC] {result.message}")

        from herald.feedback.tts import speak_and_wait

        if result.success:
            if result.data and result.data.get("spoken"):
                speak_and_wait(result.message)
            elif intent.action in ("open_app", "spotify_search", "media_control"):
                speak_and_wait("Listo")
            else:
                speak_and_wait(result.message)
        else:
            speak_and_wait(f"No pude: {result.message}")

    async def process_confirmation(self, audio_data: bytes) -> None:
        """Process a follow-up voice command for confirmation."""
        if not hasattr(self, '_awaiting_confirmation') or self._awaiting_confirmation is None:
            return

        intent = self._awaiting_confirmation
        self._awaiting_confirmation = None

        audio = audio_data
        if len(audio) < 1600:
            from herald.feedback.tts import speak_and_wait
            speak_and_wait("No escuche tu respuesta, accion cancelada.")
            return

        self.state = State.TRANSCRIBING
        language = self.config.general.language
        transcript = await asyncio.to_thread(self._stt.transcribe, audio, language)
        print(f"  [CONFIRM STT] \"{transcript}\"")

        confirm_words = self.config.permissions.confirmation.confirm_words
        cancel_words = self.config.permissions.confirmation.cancel_words

        transcript_lower = transcript.lower().strip()
        confirmed = any(w in transcript_lower for w in confirm_words)
        cancelled = any(w in transcript_lower for w in cancel_words)

        from herald.feedback.tts import speak_and_wait
        if confirmed and not cancelled:
            speak_and_wait("Confirmado, ejecutando.")
            await self._execute_intent(intent)
        else:
            speak_and_wait("Accion cancelada.")
            print("  [CANCELLED]")

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("herald.shutting_down")
        self._running = False
        self._audio.stop_stream()
        self._tts.stop()
        self._stt.unload()
        self._intent.unload()
        gc.collect()
        logger.info("herald.stopped")

    @staticmethod
    def _set_process_priority() -> None:
        """Set below-normal priority on Windows."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.GetCurrentProcess()
            kernel32.SetPriorityClass(handle, 0x00004000)  # BELOW_NORMAL
        except Exception:
            pass
