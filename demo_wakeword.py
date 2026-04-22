"""Herald Wake Word Demo — say "Hey Jarvis" to activate.

Performance-optimized pipeline:
- Always-warm models (loaded at startup, never unloaded)
- Regex fast-path for simple commands (< 10ms, no LLM)
- GBNF grammar for complex commands (valid JSON guaranteed)
- Silero VAD (700ms silence vs 1500ms energy-based)
- Latency instrumentation at every stage
"""

import faulthandler
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import sounddevice as sd

faulthandler.enable(file=sys.stderr, all_threads=True)

def _thread_exception_hook(args):
    print(f"\n[CRASH] Thread exception: {args.exc_value}")
    traceback.print_exception(args.exc_type, args.exc_value, args.exc_tb)
threading.excepthook = _thread_exception_hook

os.environ["LLAMA_LOG_LEVEL"] = "0"
sys.path.insert(0, str(Path(__file__).parent / "src"))

import openwakeword
from openwakeword.model import Model as OWWModel

from herald.audio.vad import VoiceActivityDetector
from herald.config import HeraldConfig
from herald.feedback.sounds import play_listening, play_error
from herald.feedback.tts import init_tts, speak_and_wait
from herald.intent.fast_path import try_fast_path
from herald.intent.parser import IntentParser
from herald.stt.whisper import SpeechToText
from herald.actions.registry import PluginRegistry
from herald.actions.executor import ActionExecutor
from herald.routines import RoutineManager
from herald.actions.permission import PermissionGate
from herald.gui.app import HeraldGUI, STATE_IDLE, STATE_LISTENING, STATE_PROCESSING, STATE_SPEAKING

# Thread-safe audio queue — callback puts, main loop gets
audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=500)


def _audio_callback(indata, frames, time_info, status):
    try:
        audio_q.put_nowait(indata[:, 0].copy())
    except queue.Full:
        pass


def drain_queue():
    while not audio_q.empty():
        try:
            audio_q.get_nowait()
        except queue.Empty:
            break


def get_chunk(timeout=0.1):
    try:
        return audio_q.get(timeout=timeout)
    except queue.Empty:
        return None


def main() -> None:
    config = HeraldConfig()

    models_dir = Path(__file__).parent / "models"
    llm_models = list((models_dir / "llm").glob("*.gguf"))
    if llm_models:
        phi = [m for m in llm_models if "phi" in m.name.lower()]
        qwen = [m for m in llm_models if "qwen" in m.name.lower()]
        chosen = qwen[0] if qwen else (phi[0] if phi else llm_models[0])
        config.llm.model_path = str(chosen)
        print(f"[Config] LLM: {chosen.name}")

    config.stt.model = "small"
    config.general.language = "es"
    config.llm.n_ctx = 2048
    config.llm.max_tokens = 100
    config.llm.use_grammar = True
    config.llm.use_fast_path = True

    blocksize = config.audio.blocksize  # 512 default

    # Initialize TTS engine — edge-tts (free Microsoft Neural voices)
    tts_engine = init_tts(
        engine="edge",
        edge_voice="es-ES-AlvaroNeural",
        piper_model=config.tts.piper_model,
        rate=config.tts.rate,
        language=config.general.language,
    )
    tts_engine.precache(config.tts.precached_phrases)

    # Start GUI
    gui = HeraldGUI(width=500, height=300)
    gui.start()

    # Connect TTS audio output to GUI waveform visualization
    def _on_tts_audio(chunk):
        gui.set_state(STATE_SPEAKING)
        gui.feed_audio(chunk)
    tts_engine.set_audio_callback(_on_tts_audio)

    # Load wake word model
    print("[Herald] Loading wake word model...")
    openwakeword.utils.download_models()
    oww = OWWModel(wakeword_models=["hey_jarvis_v0.1"], inference_framework="onnx")
    WW_THRESHOLD = 0.1  # Lowered — generic model needs lower threshold

    # Initialize STT + LLM — ALWAYS WARM (loaded at startup)
    print("[Herald] Loading STT model...")
    stt = SpeechToText(config.stt)
    t0 = time.time()
    stt.load()
    print(f"[Herald] STT loaded ({time.time()-t0:.1f}s)")

    print("[Herald] Loading LLM model...")
    intent_parser = IntentParser(config.llm)
    t0 = time.time()
    intent_parser.load()
    print(f"[Herald] LLM loaded ({time.time()-t0:.1f}s)")

    # Plugin system
    registry = PluginRegistry()
    registry.discover(Path(__file__).parent / "plugins")
    print(f"[Herald] Plugins: {registry.list_actions()}")
    intent_parser.set_actions_schema(registry.build_actions_schema())

    # Build GBNF grammar from plugins
    if config.llm.use_grammar:
        intent_parser.update_grammar(registry.list_actions())

    permission = PermissionGate(extra_confirm_actions=config.permissions.confirm)
    executor = ActionExecutor(registry)

    # Routines
    routine_mgr = RoutineManager(executor)
    # Load routine definitions
    # from routines.work import work_routine  # Disabled — replaced by ready_to_work
    # routine_mgr.register(work_routine)
    try:
        from routines.ready_to_work import ready_to_work_routine
        routine_mgr.register(ready_to_work_routine)
    except ImportError as e:
        print(f"[Herald] Could not load ready_to_work routine: {e}")
    print(f"[Herald] Routines: {routine_mgr.list_routines()}")

    # VAD — use config (Silero if available, energy fallback)
    vad = VoiceActivityDetector(config=config.vad, sample_rate=16000)

    print()
    print("=" * 60)
    print("  HERALD — Wake Word Demo (Performance Optimized)")
    print("=" * 60)
    print()
    print('  Say "Hey Jarvis" to activate, then speak your command.')
    print(f"  VAD engine: {vad._engine} | Blocksize: {blocksize}")
    print(f"  Fast-path: {'ON' if config.llm.use_fast_path else 'OFF'}")
    print(f"  GBNF grammar: {'ON' if config.llm.use_grammar else 'OFF'}")
    print("  Press Ctrl+C to quit.")
    print()
    print("[Herald] Listening...")

    # Start audio stream
    stream = sd.InputStream(
        samplerate=16000, channels=1, dtype="float32",
        blocksize=blocksize, device=1,
        callback=_audio_callback,
    )
    stream.start()

    try:
        while True:
            # === PHASE 1: Listen for wake word ===
            chunk = get_chunk(timeout=0.1)
            if chunk is None:
                continue

            chunk_int16 = (chunk * 32767).astype(np.int16)
            prediction = oww.predict(chunk_int16)
            max_score = max(prediction.values()) if prediction else 0
            detected = max_score > WW_THRESHOLD

            # Debug: print scores above noise floor so you can see detection attempts
            if max_score > 0.01:
                print(f"    [WW] score={max_score:.3f} {'>>> DETECTED' if detected else ''}")

            if not detected:
                continue

            try:
                # === WAKE WORD DETECTED ===
                t_wake = time.perf_counter()
                print("\n[Herald] Wake word detected!")
                oww.reset()

                # Update GUI
                gui.set_state(STATE_LISTENING)
                gui.set_status("Listening...")
                gui.set_transcript("")

                # 1. INSTANT CHIME
                play_listening()
                t_chime = time.perf_counter()

                # 2. START RECORDING
                vad.reset()
                record_chunks: list[np.ndarray] = []
                record_start = time.time()

                # 3. RECORD while user speaks
                while True:
                    chunk = get_chunk(timeout=0.2)
                    if chunk is None:
                        continue

                    record_chunks.append(chunk.copy())
                    elapsed = time.time() - record_start

                    if elapsed > 1.0 and vad.feed(chunk):
                        break
                    if elapsed > 15.0:
                        break

                t_vad = time.perf_counter()
                vad_ms = round((t_vad - t_chime) * 1000)
                gui.set_state(STATE_PROCESSING)
                gui.set_status("Processing...")
                print(f"[Herald] Processing... (recording: {vad_ms}ms)")

                # === PROCESS COMMAND ===
                full_audio = np.concatenate(record_chunks)

                if len(full_audio) < 1600:
                    speak_and_wait("No escuche nada")
                    drain_queue()
                    oww.reset()
                    print("[Herald] Listening...")
                    continue

                # STT
                transcript = stt.transcribe(full_audio, config.general.language)
                t_stt = time.perf_counter()
                stt_ms = round((t_stt - t_vad) * 1000)
                print(f"  [STT] \"{transcript}\" ({stt_ms}ms)")
                gui.set_transcript(transcript)

                if not transcript.strip():
                    speak_and_wait("No entendi")
                    drain_queue()
                    oww.reset()
                    print("[Herald] Listening...")
                    continue

                # ROUTINE CHECK — before LLM, check if it matches a routine
                matched_routine = routine_mgr.find_matching(transcript)
                if matched_routine:
                    print(f"  [ROUTINE] Matched: {matched_routine.name}")
                    import asyncio as _aio
                    _aio.run(routine_mgr.execute(matched_routine))
                    drain_queue()
                    oww.reset()
                    print()
                    print("[Herald] Listening...")
                    continue

                # INTENT — fast-path first, then LLM
                intent = None
                intent_source = ""

                if config.llm.use_fast_path:
                    intent = try_fast_path(transcript)
                    if intent is not None:
                        intent_source = "FAST"

                if intent is None:
                    intent = intent_parser.parse(transcript)
                    intent_source = "LLM"

                t_intent = time.perf_counter()
                intent_ms = round((t_intent - t_stt) * 1000)
                print(f"  [{intent_source}] {intent.action} {intent.params} ({intent_ms}ms)")

                if intent.action == "unknown":
                    speak_and_wait(f"No entendi: {transcript}")
                    drain_queue()
                    oww.reset()
                    print("[Herald] Listening...")
                    continue

                # Permission check
                perm = permission.check(intent)
                if not perm.allowed:
                    speak_and_wait(f"Bloqueado: {perm.reason}")
                    drain_queue()
                    oww.reset()
                    print("[Herald] Listening...")
                    continue

                if perm.needs_confirmation:
                    speak_and_wait("Requiere confirmacion. Confirmas?")
                    drain_queue()
                    vad.reset()
                    confirm_chunks = []
                    confirm_start = time.time()
                    while True:
                        chunk = get_chunk(timeout=0.2)
                        if chunk is None:
                            continue
                        confirm_chunks.append(chunk.copy())
                        elapsed = time.time() - confirm_start
                        if elapsed > 1.0 and vad.feed(chunk):
                            break
                        if elapsed > 10.0:
                            break

                    if confirm_chunks:
                        confirm_audio = np.concatenate(confirm_chunks)
                        confirm_text = stt.transcribe(confirm_audio, config.general.language)
                        print(f"  [CONFIRM] \"{confirm_text}\"")
                        confirmed = any(w in confirm_text.lower() for w in
                                       ["si", "yes", "confirm", "dale", "hacelo"])
                        if not confirmed:
                            speak_and_wait("Cancelado")
                            drain_queue()
                            oww.reset()
                            print("[Herald] Listening...")
                            continue

                # Execute
                import asyncio
                result = asyncio.run(executor.execute(intent))
                t_exec = time.perf_counter()
                exec_ms = round((t_exec - t_intent) * 1000)
                print(f"  [EXEC] {result.message} ({exec_ms}ms)")

                if result.success:
                    if result.data and result.data.get("spoken"):
                        speak_and_wait(result.message)
                    else:
                        speak_and_wait("Listo")
                else:
                    speak_and_wait(f"No pude: {result.message}")

                # === LATENCY SUMMARY ===
                t_end = time.perf_counter()
                total_ms = round((t_end - t_wake) * 1000)
                after_speech_ms = round((t_end - t_vad) * 1000)
                print(f"\n  [BENCH] chime={round((t_chime-t_wake)*1000)}ms "
                      f"vad={vad_ms}ms stt={stt_ms}ms "
                      f"intent={intent_ms}ms({intent_source}) exec={exec_ms}ms "
                      f"| after_speech={after_speech_ms}ms total={total_ms}ms")

            except Exception as e:
                print(f"\n  [ERROR] {e}")
                traceback.print_exc()
                speak_and_wait("Hubo un error")

            # Always clean up after each cycle
            drain_queue()
            oww.reset()
            gui.set_state(STATE_IDLE)
            gui.set_status("Listening...")
            print()
            print("[Herald] Listening...")

    except KeyboardInterrupt:
        pass
    finally:
        stream.stop()
        stream.close()
        stt.unload()
        intent_parser.unload()
        gui.stop()
        print("\n[Herald] Goodbye!")


if __name__ == "__main__":
    main()
