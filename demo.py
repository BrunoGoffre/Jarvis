"""Herald MVP Demo — Push-to-Talk voice command pipeline.

Run: python demo.py

Press ENTER to start recording, press ENTER again to stop.
Herald will transcribe your speech, parse the intent, and execute the action.

Press 'q' + ENTER to quit.
"""

import asyncio
import contextlib
import os
import sys
import time
from pathlib import Path

# Suppress C++ library stderr output (whisper.cpp, llama.cpp verbose logs)
# Must be done BEFORE importing the libraries
if sys.platform == "win32":
    os.environ["LLAMA_LOG_LEVEL"] = "0"

# Add src to path so imports work without pip install
sys.path.insert(0, str(Path(__file__).parent / "src"))

from herald.config import HeraldConfig
from herald.orchestrator import Orchestrator
from herald.utils.logging import setup_logging


def clear_input_buffer() -> None:
    """Clear any buffered input on Windows."""
    if sys.platform == "win32":
        try:
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getch()
        except Exception:
            pass


async def main() -> None:
    config = HeraldConfig()

    # Override model paths for local development
    models_dir = Path(__file__).parent / "models"
    llm_models = list((models_dir / "llm").glob("*.gguf"))
    whisper_models = list((models_dir / "whisper").glob("*.bin"))

    if llm_models:
        # Prefer Phi-3.5 if available, otherwise take first
        phi = [m for m in llm_models if "phi" in m.name.lower()]
        chosen = phi[0] if phi else llm_models[0]
        config.llm.model_path = str(chosen)
        print(f"[Config] LLM: {chosen.name}")
    else:
        print(f"[Config] STT: using model name '{config.stt.model}' (auto-download)")

    if whisper_models:
        config.stt.model_path = str(whisper_models[0])
        print(f"[Config] STT: {whisper_models[0].name}")
    else:
        # Use small multilingual model — much better accuracy for Spanish
        config.stt.model = "small"
        print(f"[Config] STT: using model '{config.stt.model}' (multilingual, auto-download)")

    # Use HyperX mic explicitly (device 1)
    config.audio.input_device = "1"

    # Spanish as primary language — LLM handles English name corrections
    config.general.language = "es"

    # Shorter warm timeout for testing
    config.resources.warm_timeout_s = 60

    # Suppress verbose logs — only show warnings and errors
    setup_logging("WARNING")

    orchestrator = Orchestrator(config)

    # Start the orchestrator in background
    run_task = asyncio.create_task(orchestrator.run())

    # Give the orchestrator time to initialize
    await asyncio.sleep(0.5)

    print()
    print("=" * 60)
    print("  HERALD MVP DEMO — Push-to-Talk")
    print("=" * 60)
    print()
    print("  ENTER  = Start/Stop recording")
    print("  q      = Quit")
    print()
    print("  Speak a command in English after pressing ENTER:")
    print("    'Open Chrome'")
    print("    'Search for Python tutorials'")
    print("    'Set a timer for 10 seconds'")
    print("    'List files in D backslash Proyectos'")
    print()

    try:
        while True:
            clear_input_buffer()
            user_input = await asyncio.to_thread(
                input, "\n[Herald] Press ENTER to speak (q to quit): "
            )

            if user_input.strip().lower() == "q":
                break

            # Activate (loads models if cold, starts recording)
            await orchestrator.activate()

            print("[Herald] >>> RECORDING — speak now! <<<")

            # Minimum recording time: 2 seconds
            await asyncio.sleep(2.0)

            clear_input_buffer()
            await asyncio.to_thread(
                input, "[Herald] >>> Press ENTER when done speaking <<<: "
            )

            # Process the recording
            await orchestrator.stop_recording_and_process()

    except KeyboardInterrupt:
        pass
    finally:
        await orchestrator.shutdown()
        run_task.cancel()
        try:
            await run_task
        except asyncio.CancelledError:
            pass
        print("\n[Herald] Goodbye!")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n[Herald] Goodbye!")
