# SPEC: Herald — Local Voice Intelligence System

**Author:** Bruno Goffredo
**Date:** 2026-04-04
**Status:** Draft
**Version:** 1.0

---

## 1. Overview & Goals

**Herald** is a local voice intelligence system that listens, understands, and acts on voice commands, ambient sounds, and hand gestures — all running 100% offline on the user's machine.

**ABSOLUTE RULE: Zero network access.** Herald makes NO HTTP requests, NO API calls, NO curl, NO network connections of any kind. Every model, every library, every inference runs in-process or via local library bindings. This is non-negotiable — the system has too many capabilities to allow any network access.

### Why "Herald"?

A herald listens, interprets context, and delivers messages on behalf of someone. The name is unique and has no major naming collisions with existing projects.

### Wake Word: "Biwen"

The system is activated by saying **"Biwen"**. This is the wake word — like "Hey Siri" or "Alexa", but ours is "Biwen". It's short, distinctive, and unlikely to be confused with common words.

### Goals

1. **Voice control** — Execute actions on the local machine via natural language voice commands
2. **Sound awareness** — Recognize ambient sounds (claps, whistles, snaps) and trigger automations
3. **Gesture recognition** — Respond to hand gestures captured by webcam
4. **Intelligent actions** — Use a local LLM to parse intent and figure out HOW to execute, not just WHAT
5. **Safety first** — Permission system prevents risky/destructive actions without explicit confirmation
6. **Extensible** — Plugin system for adding custom actions
7. **Multilingual-ready** — English first, architected for Spanish and other languages
8. **Personal learning project** — Ambitious but achievable for a solo developer

### Non-Goals

- Cloud/SaaS deployment
- Multi-user support
- Mobile apps
- Smart home integration (out of scope for v1)
- Production-grade reliability guarantees

---

## 2. Hardware & Environment

| Component | Spec |
|-----------|------|
| **OS** | Windows 11 (WSL2 available) |
| **GPU** | AMD Radeon RX 6800 XT 16GB VRAM (RDNA2) |
| **GPU Accel** | Vulkan (primary), DirectML (fallback) — NO CUDA |
| **Audio** | System microphone via Windows audio stack |
| **Camera** | Webcam (Phase 3 only) |
| **Runtime** | Windows-native Python (NOT WSL2) for direct mic/cam access |
| **Project Path** | `D:\Proyectos\Herald\` |

### AMD GPU Considerations

- **No CUDA** — all GPU-accelerated libraries must use Vulkan or DirectML
- **whisper.cpp**: Embedded via `pywhispercpp` Python bindings (in-process, no HTTP server). Vulkan backend. Fallback: CPU
- **llama.cpp**: Embedded via `llama-cpp-python` Python bindings (in-process, no HTTP server). Vulkan backend. Fallback: CPU
- **16GB VRAM** is sufficient to run both models — whisper uses VRAM briefly during transcription, LLM keeps model resident

---

## 3. Resource Optimization Architecture

> **Herald runs 24/7 as a background service. Resource optimization is the #1 architectural priority.**
> When idle, Herald must be invisible to the system. When active, it uses what it needs and releases everything when done.

### 3.1 State Machine & Resource Levels

| State | Description | CPU | RAM | VRAM | Threads |
|-------|-------------|-----|-----|------|---------|
| **IDLE** | Wake word listening only | <1% | ~80MB | 0 | 3 |
| **ACTIVATED** | Chime played, recording starts, models loading in background | 15-30% burst | rising to ~2.5GB | rising to ~2.5GB | 5 |
| **RECORDING** | User speaking, models loading or ready | 5-10% | ~2.5GB | ~2.5GB | 3 |
| **TRANSCRIBING** | Whisper processing audio buffer | GPU burst | ~2.5GB | ~2.5GB | 3 |
| **PARSING** | LLM parsing intent from transcript | GPU burst | ~2.5GB | ~2.5GB | 3 |
| **EXECUTING** | Action running | varies | ~2.5GB | ~2.5GB | 3 |
| **WARM** | Models loaded, waiting for next command | <1% | ~2.5GB | ~2.5GB | 3 |

**State transitions:**

```
IDLE ──[wake word]──> ACTIVATED ──[chime played]──> RECORDING ──[silence]──> TRANSCRIBING
 ^                                                                                |
 |                                                                                v
 +──[warm_timeout 5min]── WARM <──[action done]── EXECUTING <── PARSING <────────+
                            |
                            +──[wake word]──> RECORDING (instant, models already loaded)
```

**Key insight:** The user's natural speaking time (2-4 seconds) is our free model-loading window. The chime is instant (OpenWakeWord is always active). Models load in parallel while the user speaks.

### 3.2 Model Lifecycle Manager

The `ModelManager` owns ALL model loading/unloading. No other module touches model instances.

**Loading strategy:**
- **Startup:** Herald boots to IDLE in <500ms. NO models loaded. Only OpenWakeWord (~15MB) + audio capture
- **On wake word (cold):** Both Whisper + LLM load in parallel via `ThreadPoolExecutor(max_workers=2)` while recording starts immediately
- **On wake word (warm):** Models already loaded, skip straight to RECORDING — instant response

**Unloading strategy:**
- After command execution → enter WARM state
- 5-minute inactivity timer starts
- If wake word during WARM → reset timer, stay warm
- If timer expires → `del model` + `gc.collect()` → VRAM freed → back to IDLE

**VRAM release:** `llama-cpp-python` calls `llama_free()` in `__del__()`. `pywhispercpp` calls `whisper_free()`. After `del` + `gc.collect()`, VRAM returns to baseline.

### 3.3 Parallel Model Loading

During ACTIVATED state:
```
[wake word fires]
  ├── Play chime (instant, <50ms)
  ├── Start audio recording (instant)
  ├── Thread 1: load Whisper model from disk → VRAM
  └── Thread 2: load LLM model from disk → VRAM
[user speaks for 2-4 seconds]
[silence detected → models ready → process]
```

On NVMe SSD, parallel load takes ~2-3 seconds. The user's speech naturally covers this time.

**Graceful degradation:** If models aren't ready when recording ends, Herald plays a "thinking" tone and waits (up to 30s hard timeout). This only happens with very short commands on slow hardware.

### 3.4 Warm Window

After each command, models stay in memory for **5 minutes** (configurable). This creates a "burst" usage pattern:
- User gives 3 commands in 2 minutes → models stay warm, all instant
- User stops → 5 minutes pass → models unloaded → back to ~80MB RAM, 0 VRAM

### 3.5 Thread Management

| Thread | IDLE | ACTIVATED | RECORDING | TRANSCRIBING | PARSING | EXECUTING | WARM |
|--------|------|-----------|-----------|--------------|---------|-----------|------|
| `main` (asyncio) | run | run | run | run | run | run | run |
| `audio-capture` | run | run | run | run | run | run | run |
| `wake-word` | run | run | **stop** | **stop** | **stop** | **stop** | run |
| `model-loader-0` | -- | run | -- | -- | -- | -- | -- |
| `model-loader-1` | -- | run | -- | -- | -- | -- | -- |

- `audio-capture` runs 24/7 — stopping/restarting causes pops and latency. CPU cost when not recording: <0.1%
- `wake-word` stops during active processing (saves 2-5% CPU), restarts in WARM
- `model-loader` threads are ephemeral — exist only during model loading

### 3.6 Audio Capture Optimization

- **Blocksize:** 2048 frames at 16kHz = 128ms per callback (sweet spot: low CPU, acceptable latency)
- **Pre-buffer ring:** Keeps last 0.5s of audio always, so we capture speech onset before recording officially starts
- **No polling:** PortAudio callback is interrupt-driven, sleeps automatically between callbacks
- **Idle cost:** ~7.8 callbacks/second, each copying 4KB. Unmeasurable CPU impact.

### 3.7 Process Priority

- **Below-normal priority** (`BELOW_NORMAL_PRIORITY_CLASS`) on Windows
- Never competes with IDE, browser, or games for CPU
- Model-loader threads temporarily boosted to normal during ACTIVATED for fast loading
- NOT idle priority — that would stall LLM inference whenever any other app uses CPU

### 3.8 Memory-Mapped Models

**Decision: `use_mmap=False` for llama-cpp-python.**

With mmap, the first inference triggers thousands of page faults (unpredictable latency). With explicit `read()`, loading is ~0.5s slower but inference latency is deterministic with zero page faults. The extra load time is hidden behind the recording phase anyway.

### 3.9 Boot Time Budget

| Step | Time | RAM |
|------|------|-----|
| Process priority | <1ms | 0 |
| PortAudio init | ~50ms | ~5MB |
| Wake word model | ~200ms | ~15MB |
| Python runtime + imports | ~200ms | ~60MB |
| **Total** | **~450ms** | **~80MB** |

Herald is listening for "Biwen" within half a second of launching. No splash screen, no loading bar.

### 3.10 Resource Monitoring

A lightweight daemon thread samples metrics every 5 seconds (debug builds only):
- CPU %, RSS MB, thread count, current state
- GPU VRAM usage (via AMD GPU tools)
- Threshold alerts: e.g., if RSS > 150MB in IDLE, log a warning (memory leak detection)

---

## 4. Model Selection & Swapping

### 4.1 Design Principle: Models Are Config, Not Code

Herald treats models as **interchangeable GGUF files**. Changing a model is a one-line config change — no code modifications needed. This lets the user experiment with different models to find what works best for their use case and hardware.

### 4.2 Model Directory Structure

```
~/.herald/models/
  whisper/
    ggml-tiny.en.bin        # ~75MB  — fastest, lower accuracy
    ggml-base.en.bin        # ~150MB — good balance (default)
    ggml-small.en.bin       # ~500MB — better accuracy, slower
    ggml-medium.en.bin      # ~1.5GB — best accuracy, needs GPU
  llm/
    phi-3-mini-4k-q4_k_m.gguf        # ~2.2GB
    llama-3.2-3b-q4_k_m.gguf         # ~2GB
    llama-3.2-1b-q4_k_m.gguf         # ~0.7GB
    qwen2.5-3b-q4_k_m.gguf           # ~2GB
```

The user downloads whichever models they want to try and points the config at them. Herald auto-resolves paths from `~/.herald/models/` by default.

### 4.3 Switching Models

Change `config.toml` and restart Herald:

```toml
[stt]
model = "small.en"    # was "base.en" — now using higher accuracy model

[llm]
model = "phi-3-mini-4k-q4_k_m"   # was "llama-3.2-3b-q4_k_m" — trying Phi-3
```

Or point to any arbitrary GGUF path:

```toml
[llm]
model_path = "D:\\Models\\my-custom-model.gguf"   # absolute path overrides auto-resolve
```

### 4.4 Recommended Models for Testing

| Model | Size | VRAM | Best For | Notes |
|-------|------|------|----------|-------|
| **Phi-3 Mini 3.8B Q4** | ~2.2GB | ~2.5GB | Structured JSON output | Excellent instruction following |
| **Qwen 2.5 3B Q4** | ~2GB | ~2.3GB | Multilingual intent parsing | Good for future Spanish support |
| **Llama 3.2 3B Q4** | ~2GB | ~2.3GB | General purpose | Solid baseline |
| **Llama 3.2 1B Q4** | ~0.7GB | ~1GB | Speed-critical / low VRAM | Acceptable for simple commands |

For Whisper STT:

| Model | Size | VRAM | Accuracy | Speed |
|-------|------|------|----------|-------|
| **tiny.en** | ~75MB | ~100MB | Basic | <0.5s |
| **base.en** | ~150MB | ~200MB | Good (default) | ~1s |
| **small.en** | ~500MB | ~500MB | Very good | ~2s |
| **medium.en** | ~1.5GB | ~1.5GB | Excellent | ~3-4s |

### 4.5 Model Validation at Startup

When Herald starts (or transitions from IDLE → ACTIVATED), it validates:
1. Model file exists at the resolved path
2. File is a valid GGUF (for LLM) or GGML (for Whisper) by reading the magic bytes
3. If validation fails → log error, play error sound, stay in IDLE

### 4.6 LLM System Prompt Portability

The intent parser's system prompt is designed to work with ANY instruction-following LLM. It does NOT rely on model-specific tokens or chat templates — `llama-cpp-python` handles chat template detection from the GGUF metadata automatically.

The prompt focuses on:
- Clear JSON output schema
- List of available plugins with descriptions
- Examples of intent parsing
- Language instruction (English, configurable)

This means switching from Llama to Phi-3 to Qwen requires zero prompt changes.

---

## 5. Pipeline Architecture

Herald uses a pipeline architecture within a single Python process using `asyncio`, with CPU-bound work offloaded to thread pools.

```
                         +-----------------------+
                         |    Audio Input (mic)   |
                         |     (sounddevice)      |
                         +----------+------------+
                                    |
                         raw audio stream (16kHz mono)
                                    |
                    +---------------+---------------+
                    |                               |
          +---------v----------+          +---------v----------+
          |  Wake Word Detector |          |  Sound Classifier  |
          |   (OpenWakeWord)    |          |  (YAMNet) [Phase 2]|
          +---------+----------+          +---------+----------+
                    |                               |
              wake detected                   sound event
                    |                               |
          +---------v----------+          +---------v----------+
          | Speech-to-Text     |          |   Event Router     |
          | (pywhispercpp)     |          |   [Phase 2]        |
          +---------+----------+          +--------------------+
                    |
              transcribed text
                    |
          +---------v----------+
          |   Intent Parser    |
          | (llama-cpp-python) |
          +---------+----------+
                    |
            structured intent (JSON)
                    |
          +---------v----------+
          |  Permission Gate   |
          +---------+----------+
                    |
          execute? ──+── destructive?
             |               |
         auto-exec     confirm flow
             |               |
          +---------v-------v--+
          |   Action Executor  |
          |   (plugin system)  |
          +---------+----------+
                    |
          +---------v----------+
          |  Feedback Manager  |
          | (sounds + toasts)  |
          +--------------------+
```

### Process Model

- **Single Python process** with asyncio event loop — NO external services, NO HTTP calls
- **Audio capture**: Dedicated thread (sounddevice callback) → asyncio queue
- **Wake word detection**: Runs continuously on audio stream (CPU, ~2-5% usage)
- **STT**: `pywhispercpp` loaded in-process, called on-demand when activated
- **LLM inference**: `llama-cpp-python` loaded in-process, model kept resident in VRAM
- All ML models are loaded as Python library bindings — zero network access

### Embedded Libraries (No External Services)

| Component | Library | How It Runs |
|-----------|---------|-------------|
| **STT** | `pywhispercpp` | Python binding to whisper.cpp, in-process, Vulkan GPU |
| **LLM** | `llama-cpp-python` | Python binding to llama.cpp, in-process, Vulkan GPU |
| **Wake word** | `openwakeword` | Pure Python, in-process, CPU |

Herald embeds ALL inference — no HTTP servers, no subprocesses, no network calls. Models are GGUF files loaded from disk at startup.

---

## 4. Component Breakdown

### 4.1 AudioCapture

**Responsibility:** Continuous microphone input, feeds raw audio to pipeline.

- **Library:** `sounddevice` (wraps PortAudio)
- **Config:** 16kHz sample rate, mono, `float32` dtype
- **Pattern:** Callback-based capture in dedicated thread → asyncio queue
- **Best practices:**
  - Use callback mode (not blocking `read()`)
  - `blocksize=1024` (power of 2)
  - Set `latency='low'` on Windows
  - Do NOT process audio in the callback — push to queue only

### 4.2 WakeWordDetector

**Responsibility:** Detects **"Biwen"** in the continuous audio stream.

- **Library:** OpenWakeWord
- **Model:** Custom-trained "Biwen" model (will require training with synthetic + real audio samples)
- **Prototyping fallback:** Start with built-in "hey jarvis" model until "Biwen" model is trained
- **CPU usage:** ~2-5% of a single core
- **Latency:** ~50-100ms detection
- **False positive mitigation:**
  - Configurable detection threshold
  - Two-stage activation: wake word → chime → 5s window for speech → if no speech, return to idle

### 4.3 PushToTalk

**Responsibility:** Keyboard hotkey activation as alternative to wake word.

- **Library:** `pynput` (global keyboard listener)
- **Default hotkey:** `Ctrl+Shift+H`
- **Behavior:** Hold to record, release to process (or toggle mode configurable)

### 4.4 SpeechToText

**Responsibility:** Converts speech audio buffer to text.

- **Library:** `pywhispercpp` — Python bindings for whisper.cpp, loaded in-process
- **Model:** `base.en` GGUF (default), configurable up to `medium.en`
- **GPU:** Vulkan backend. Fallback: CPU
- **Target latency:** <2 seconds for a typical command
- **Integration:** Direct Python function call — NO HTTP, NO subprocess
- **Model path:** `~/.herald/models/whisper/ggml-base.en.bin`

### 4.5 IntentParser

**Responsibility:** Parses transcribed text into structured intent + parameters using a local LLM.

- **Library:** `llama-cpp-python` — Python bindings for llama.cpp, loaded in-process
- **Model:** Llama 3.2 3B (Q4_K_M GGUF). Fallback: 1B if VRAM constrained
- **GPU:** Vulkan backend via llama.cpp. Fallback: CPU
- **Temperature:** 0.1 (low, deterministic)
- **Max tokens:** 256
- **Model path:** `~/.herald/models/llm/llama-3.2-3b-q4_k_m.gguf`
- **Integration:** Direct Python function call — NO HTTP, NO subprocess

**System prompt design:**

The LLM receives:
1. A system prompt explaining it's an intent parser
2. A list of available plugins with their `name`, `description`, `llm_hint`, and `Params` schema
3. The user's transcribed text

It returns structured JSON:

```json
{
  "action": "open_app",
  "params": {
    "app_name": "Chrome"
  },
  "confidence": 0.95,
  "reasoning": "User wants to launch the Chrome browser"
}
```

**Validation rules (applied BEFORE execution):**
- `action` must exist in the plugin registry
- `params` must pass the plugin's Pydantic schema validation
- No parameter may contain shell injection patterns (`;`, `|`, `&&`, `>`, `<`, `$()`, backticks)
- If validation fails → reject with feedback

### 4.6 PermissionGate

**Responsibility:** Guards against destructive/irreversible actions only.

**Philosophy:** If the user asked for it, do it. The user explicitly spoke a command — re-asking "are you sure?" for normal operations is annoying and defeats the purpose. Confirmation is ONLY for actions that are destructive or irreversible.

**Two tiers:**

| Level | Behavior | When |
|-------|----------|------|
| **execute** | Run immediately, no questions asked | Everything by default — the user just asked for it |
| **confirm** | Show notification + audio cue, wait for voice confirmation (10s timeout, default=cancel) | Only destructive/irreversible actions |

**Actions that require confirmation (confirm tier):**
- Deleting files or folders
- Modifying OS configuration (registry, firewall, services, network)
- Modifying or deleting credentials, API keys, or certificates
- Formatting disks or partitions
- Uninstalling programs
- Killing system-critical processes
- Any action that cannot be easily undone

**Everything else executes immediately** — opening apps, running shell commands, web searches, timers, file creation, file moves, etc.

**Rules:**
- Plugins declare `requires_confirmation = True/False`
- Config can add more actions to the confirm list (never remove from it)
- Unknown/unrecognized actions default to `execute`
- All actions (confirmed or not) are logged to audit trail

### 4.7 ActionExecutor

**Responsibility:** Dispatches validated intents to the correct plugin and runs them.

- Looks up plugin by `action` name
- Instantiates `Params` from the intent JSON
- Calls `plugin.execute(params)` in a thread pool (non-blocking)
- Captures result or error
- Passes to FeedbackManager

### 4.8 FeedbackManager

**Responsibility:** Communicates results back to the user.

**Primary mode: Sound effects + Windows toast notifications**

| Event | Sound | Toast |
|-------|-------|-------|
| Wake word detected | Short chime | -- |
| Recording started | Subtle "boop" | -- |
| Recording ended | Subtle "beep" | -- |
| Action executed OK | Success chime | Result summary |
| Needs confirmation | Alert tone | Action description + 10s countdown |
| Action blocked | Error tone | Explanation of why |
| Action failed | Error tone | Error message |
| STT/LLM error | Error tone | "Sorry, I didn't catch that" |

- **Sound playback:** `playsound` or `pygame.mixer` (WAV files in `assets/sounds/`)
- **Toast notifications:** `plyer` or `win10toast-click`
- **Optional TTS (Phase 2):** `pyttsx3` (offline, Windows SAPI)

### 4.9 ConfigManager

**Responsibility:** Loads, validates, and provides configuration.

- **Format:** TOML (`~/.herald/config.toml`)
- **Validation:** Pydantic models
- **Hot reload:** Watch config file for changes (Phase 2)

### 4.10 Orchestrator

**Responsibility:** Main pipeline coordinator. Manages component lifecycle, wires stages together.

- Entry point: `python -m herald`
- Creates all components, connects them via asyncio queues
- Handles graceful shutdown (Ctrl+C)
- Manages the state machine: `idle → listening → recording → processing → executing → idle`

---

## 5. Safety & Permission System

**Core principle:** If the user said it, do it. Don't re-ask for things the user just explicitly requested. Only guard against destructive/irreversible actions.

### Layer 1: LLM Output Validation (runtime)

Before any action executes:
1. Action name exists in plugin registry (no hallucinated actions)
2. Parameters pass Pydantic schema validation
3. No shell injection patterns in string parameters (`; | && > < $()` backticks)

If ANY check fails → action is rejected with feedback.

### Layer 2: The Commandments — Destructive Action Confirmation

> **These rules are ABSOLUTE. They apply to ALL modes (wake word, push-to-talk, any future mode). They cannot be disabled, bypassed, overridden by config, or skipped under any circumstance. They are hardcoded into the permission gate. No code path may circumvent them.**

Actions flagged as `requires_confirmation = True` trigger a mandatory confirmation flow:

1. Play attention sound + show Windows toast describing what will happen
2. 10-second countdown
3. User confirms via voice ("yes", "confirm", "do it") or dismisses ("no", "cancel", "stop")
4. No response in 10 seconds → action cancelled (fail-safe default)
5. Confirmation words are configurable, but the FLOW is not — it always happens

**The Commandments — actions that ALWAYS require confirmation:**
1. Deleting files or folders
2. Modifying OS configuration (registry, firewall, services, network settings)
3. Modifying or deleting credentials, API keys, certificates, or secrets
4. Formatting disks or partitions
5. Uninstalling programs
6. Killing system-critical processes
7. Modifying system startup/boot configuration
8. Any action that cannot be easily undone

**These commandments are enforced in code, not in config.** The config can ADD more actions to the confirmation list, but can NEVER remove a commandment. Even if a plugin sets `requires_confirmation = False`, the permission gate overrides it if the action matches a commandment pattern.

**Everything else executes immediately** — opening apps, running commands, web searches, timers, file creation, file moves, etc.

### Audit Log

Every action (executed, confirmed, cancelled, failed) is logged to:
`~/.herald/logs/actions.jsonl`

Format:
```json
{
  "timestamp": "2026-04-04T15:30:00Z",
  "transcript": "delete all files in the temp folder",
  "intent": {"action": "shell_command", "params": {"command": "rm -rf C:\\temp\\*"}},
  "confirmation_required": true,
  "decision": "confirmed",
  "result": "success"
}
```

---

## 6. Plugin System

### Plugin Protocol

Actions are Python classes in `plugins/`. Each follows a simple protocol:

```python
# plugins/open_app.py
from herald.actions.plugin import Action, ActionResult

class OpenApp(Action):
    name = "open_app"
    description = "Opens a desktop application by name"
    requires_confirmation = False  # User asked for it — just do it
    llm_hint = "Use when the user wants to open, launch, or start an application"

    class Params(Action.Params):
        app_name: str

    async def execute(self, params: Params) -> ActionResult:
        import subprocess
        subprocess.Popen(["cmd", "/c", "start", "", params.app_name], shell=False)
        return ActionResult(success=True, message=f"Opened {params.app_name}")
```

### Plugin Discovery

On startup, Herald:
1. Scans `plugins/` directory (built-in)
2. Scans `~/.herald/plugins/` directory (user custom)
3. Loads all `Action` subclasses
4. Registers them in the plugin registry
5. Injects their metadata into the LLM system prompt

User plugins override built-in plugins by `name`.

### Built-in Plugins (Phase 1 MVP)

| Plugin | Confirms? | Description |
|--------|-----------|-------------|
| `open_app` | No | Opens a desktop application |
| `web_search` | No | Opens browser with search query |
| `set_timer` | No | Sets a countdown timer with notification |
| `shell_command` | No | Runs a shell command — user asked for it |

---

## 7. Configuration

Single TOML file: `~/.herald/config.toml`

```toml
[general]
language = "en"                    # "en", "es", etc.
log_level = "INFO"                 # DEBUG, INFO, WARNING, ERROR

[activation]
mode = "both"                      # "wake_word", "push_to_talk", "both"
wake_word = "biwen"
push_to_talk_key = "ctrl+shift+h"
push_to_talk_mode = "hold"         # "hold" (hold to record) or "toggle"

[audio]
input_device = "default"           # device name or index
sample_rate = 16000
silence_timeout_ms = 1500          # silence duration to stop recording

[stt]
model = "base.en"                  # tiny.en, base.en, small.en, medium.en
model_path = ""                    # auto-resolved to ~/.herald/models/whisper/
gpu = true                         # Use Vulkan if available, else CPU

[llm]
model = "llama-3.2-3b-q4_k_m"     # GGUF model name
model_path = ""                    # auto-resolved to ~/.herald/models/llm/
gpu = true                         # Use Vulkan if available, else CPU
temperature = 0.1
max_tokens = 256
n_gpu_layers = -1                  # -1 = offload all layers to GPU

[feedback]
mode = "sounds_and_toasts"         # "sounds_and_toasts", "tts", "all", "silent"
notification_timeout_s = 5

[permissions]
# Add extra actions that should require confirmation (beyond plugin defaults)
# confirm = ["some_custom_action"]

[permissions.confirmation]
timeout_s = 10
confirm_words = ["yes", "confirm", "do it", "go ahead"]
cancel_words = ["no", "cancel", "stop", "nevermind"]
default_on_timeout = "cancel"      # "cancel" or "execute"
```

---

## 8. Directory Structure

```
D:\Proyectos\Herald\
|-- src/
|   +-- herald/
|       |-- __init__.py
|       |-- __main__.py              # Entry point: python -m herald
|       |-- orchestrator.py          # Main pipeline coordinator
|       |-- config.py                # Pydantic config models + TOML loader
|       |-- audio/
|       |   |-- __init__.py
|       |   |-- capture.py           # AudioCapture (sounddevice)
|       |   +-- vad.py               # Voice activity detection
|       |-- activation/
|       |   |-- __init__.py
|       |   |-- wake_word.py         # OpenWakeWord integration
|       |   +-- push_to_talk.py      # Keyboard hotkey listener (pynput)
|       |-- stt/
|       |   |-- __init__.py
|       |   +-- whisper.py           # whisper.cpp integration
|       |-- intent/
|       |   |-- __init__.py
|       |   |-- parser.py            # LLM intent parsing via llama-cpp-python
|       |   +-- prompts.py           # System prompts for the LLM
|       |-- actions/
|       |   |-- __init__.py
|       |   |-- plugin.py            # Base Action class + protocol
|       |   |-- registry.py          # Plugin discovery + registration
|       |   |-- permission.py        # PermissionGate
|       |   +-- executor.py          # ActionExecutor
|       |-- feedback/
|       |   |-- __init__.py
|       |   |-- manager.py           # FeedbackManager
|       |   |-- sounds.py            # Sound playback (WAV)
|       |   |-- toasts.py            # Windows toast notifications
|       |   +-- tts.py               # Optional TTS (Phase 2)
|       +-- utils/
|           |-- __init__.py
|           +-- logging.py           # Structured JSON logging
|-- plugins/                         # Built-in action plugins
|   |-- __init__.py
|   |-- open_app.py
|   |-- web_search.py
|   |-- set_timer.py
|   +-- shell_command.py
|-- assets/
|   +-- sounds/
|       |-- listening.wav
|       |-- recording_start.wav
|       |-- recording_end.wav
|       |-- success.wav
|       |-- error.wav
|       +-- confirm.wav
|-- tests/
|   |-- __init__.py
|   |-- test_config.py
|   |-- test_intent_parser.py
|   |-- test_permission_gate.py
|   +-- test_plugin_registry.py
|-- docs/
|   +-- SPEC-HERALD-V1.md           # This file
|-- pyproject.toml
|-- README.md
+-- .gitignore
```

---

## 9. Phase Plan

### Phase 1 — Voice Commands (MVP)

**Goal:** Say "Biwen, open Chrome" and Chrome opens. Full end-to-end pipeline, zero network access.

**Scope:**
- AudioCapture with sounddevice
- WakeWordDetector with OpenWakeWord (use built-in "hey jarvis" initially, train "Biwen" later)
- PushToTalk with pynput hotkey
- SpeechToText with pywhispercpp (Vulkan, `base.en` GGUF)
- IntentParser with llama-cpp-python (Llama 3.2 3B Q4_K_M GGUF, in-process)
- PermissionGate (2-tier: execute + commandment confirmation)
- ActionExecutor with plugin registry
- FeedbackManager (sounds + toasts)
- ConfigManager (TOML + Pydantic)
- 4 built-in plugins: `open_app`, `web_search`, `set_timer`, `shell_command`
- Audit logging

**NOT in Phase 1:**
- TTS feedback
- Sound classification
- Gesture recognition
- Custom wake word training UI
- GUI settings panel
- Multi-language support
- System tray icon

**Acceptance Criteria:**
- [ ] Wake word detection works reliably in a quiet room
- [ ] Push-to-talk hotkey activates recording
- [ ] STT transcribes a command in <2 seconds
- [ ] LLM parses intent and returns structured JSON in <1 second
- [ ] "Open Chrome" → Chrome opens
- [ ] "Search for Python asyncio tutorial" → browser opens with search
- [ ] "Set a timer for 5 minutes" → timer starts, notification at end
- [ ] "Run ls in my projects folder" → executes immediately (not destructive)
- [ ] "Delete the temp folder" → asks for confirmation (commandment: file deletion)
- [ ] Commandment confirmation cannot be bypassed in any mode
- [ ] All actions logged to audit file
- [ ] Config file controls all behavior

**Estimated effort:** 2-3 weekends

### Phase 2 — Sound Classification + Polish

**Goal:** Herald recognizes ambient sounds and triggers automations. Voice pipeline is polished.

**Additions:**
- SoundClassifier with YAMNet (TFLite) on parallel audio stream
- Sound-to-action mapping rules (configurable)
- Optional TTS feedback via pyttsx3
- Spanish language support (swap Whisper model, Spanish LLM prompt)
- Conversation context (last 3 exchanges for follow-up commands)
- Additional plugins: `volume_control`, `get_weather`, `clipboard`, `window_management`
- System tray icon with status indicator

**Estimated effort:** 3-4 weekends

### Phase 3 — Gesture Recognition

**Goal:** Herald responds to hand gestures via webcam.

**Additions:**
- GestureTracker with MediaPipe Hands (CPU)
- Gesture-to-action mapping (thumbs-up=confirm, palm=cancel, point=select)
- Gesture as confirmation method (alternative to voice)
- Presence detection (pause when user leaves desk)

**Estimated effort:** 4-5 weekends

---

## 10. Tech Stack Summary

| Component | Technology | GPU? | Network? | Phase |
|-----------|-----------|------|----------|-------|
| Audio capture | `sounddevice` | No | No | 1 |
| Wake word | `openwakeword` | No (CPU) | No | 1 |
| Push-to-talk | `pynput` | No | No | 1 |
| Speech-to-text | `pywhispercpp` (in-process) | Yes (Vulkan) | **No** | 1 |
| Intent parsing | `llama-cpp-python` (in-process) | Yes (Vulkan) | **No** | 1 |
| Permission system | Pure Python (hardcoded commandments) | No | No | 1 |
| Plugin system | Python class protocol | No | No | 1 |
| Toast notifications | `plyer` | No | No | 1 |
| Sound playback | `pygame.mixer` | No | No | 1 |
| Config | TOML + Pydantic | No | No | 1 |
| Logging | `structlog` (JSON) | No | No | 1 |
| Sound classification | YAMNet (TFLite) | No (CPU) | No | 2 |
| TTS | `pyttsx3` (Windows SAPI) | No | No | 2 |
| Gesture tracking | MediaPipe | No (CPU) | No | 3 |

---

## 11. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| pywhispercpp Vulkan build fails on RX 6800 XT | STT doesn't use GPU | Fallback: CPU mode (still fast for base.en). Test GPU first before building anything else. |
| llama-cpp-python Vulkan build fails | LLM doesn't use GPU | Fallback: CPU mode (slower but works for 3B model). Pre-build with `CMAKE_ARGS="-DGGML_VULKAN=on"`. |
| Wake word false positives | Herald activates randomly | Two-stage: wake word → chime → 5s speech window. Tune threshold. |
| LLM hallucinating actions | Tries to execute nonexistent plugins | Strict validation: action must exist in registry, params must pass Pydantic. |
| VRAM contention (whisper + LLM) | OOM or slow inference | whisper uses VRAM briefly. LLM keeps model resident. 16GB is enough. Fallback: `tiny.en` model. |
| Audio issues on Windows | Mic doesn't work in Python | `sounddevice` is mature. Test with `python -m sounddevice`. Use WASAPI backend if default fails. |
| Scope creep | Never ships | Phase 1 is deliberately small. 4 plugins. Ship it, use it, iterate. |

---

## 12. Prerequisites (Before Coding)

1. **Download GGUF models** to `~/.herald/models/`:
   - Whisper: `ggml-base.en.bin` from huggingface.co/ggerganov/whisper.cpp
   - LLM: `llama-3.2-3b-q4_k_m.gguf` from huggingface.co/bartowski or TheBloke
2. **Install `llama-cpp-python` with Vulkan:** `CMAKE_ARGS="-DGGML_VULKAN=on" pip install llama-cpp-python`
3. **Install `pywhispercpp` with Vulkan** (or build from source with Vulkan enabled)
4. **Test microphone** with `python -m sounddevice`
5. **Verify GPU acceleration** — run a quick transcription and LLM inference test

If Vulkan builds fail, both libraries fall back to CPU mode — still functional, just slower.

---

## 13. Success Metrics

| Metric | Target |
|--------|--------|
| Wake word detection accuracy | >95% in quiet room |
| Wake word false positive rate | <1 per hour |
| STT latency (command length utterance) | <2 seconds |
| Intent parsing latency | <1 second |
| End-to-end (speak → action executed) | <5 seconds |
| Permission gate accuracy | 100% (blocked actions NEVER execute) |

---

*This spec is a living document. Update as implementation reveals new constraints or opportunities.*
