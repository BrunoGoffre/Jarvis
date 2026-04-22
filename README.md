# Herald

Local voice intelligence system. Voice commands, sound recognition, and gesture control — all running 100% offline. Zero network access at runtime.

Say **"Biwen, open Chrome"** and it opens Chrome. A local LLM understands the intent — no hardcoded commands. Destructive actions (file deletion, OS config, credentials) always require voice confirmation.

---

## Table of contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Models — download guide](#models--download-guide)
  - [Directory layout](#directory-layout)
  - [LLM (intent parsing) — required](#1-llm-intent-parsing--required)
  - [Speech-to-text (Whisper) — required](#2-speech-to-text-whisper--required)
  - [Text-to-speech (Piper) — required if TTS enabled](#3-text-to-speech-piper--required-if-tts-enabled)
  - [Voice Activity Detection (Silero VAD) — auto-downloaded](#4-voice-activity-detection-silero-vad--auto-downloaded)
  - [Wake word (OpenWakeWord) — auto-downloaded + custom training](#5-wake-word-openwakeword--auto-downloaded--custom-training)
- [Configuration](#configuration)
- [Running](#running)
- [Project structure](#project-structure)
- [Phases](#phases)
- [License](#license)

---

## Requirements

- **Python** 3.11+
- **OS**: Windows 11 (primary target), Linux/macOS should work but are untested
- **GPU** (optional): any Vulkan-capable GPU for LLM acceleration; CPU fallback works out of the box
- **Disk**: ~4–6 GB for models (LLM + Whisper + Piper)
- **RAM**: 8 GB minimum, 16 GB recommended

---

## Installation

```bash
# Clone
git clone https://github.com/BrunoGoffre/Jarvis.git
cd Jarvis

# Create and activate a virtualenv (adjust for your shell)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS

# Install — CPU only
pip install -e ".[dev,tts]"

# Install — with Vulkan GPU support for the LLM
CMAKE_ARGS="-DGGML_VULKAN=on" pip install -e ".[dev,tts]"
```

Optional extras:

```bash
pip install -e ".[sound-classification]"   # Phase 2: claps/whistles
pip install -e ".[gestures]"               # Phase 3: webcam gestures
```

---

## Models — download guide

Herald never downloads models at runtime. Everything must be in place before the first launch.

### Directory layout

Models are resolved from the repo root `models/` folder ([src/herald/config.py:24](src/herald/config.py#L24)):

```
models/
├── llm/          # GGUF files for intent parsing
├── whisper/      # Whisper STT models (.bin for whisper.cpp, or CT2 dirs for faster-whisper)
├── piper/        # Piper TTS voice (.onnx + .onnx.json pair)
└── vad/          # Silero VAD (.onnx) — optional, auto-downloaded otherwise
```

Create them if they don't exist:

```bash
mkdir -p models/llm models/whisper models/piper models/vad
```

> **Tip:** on Windows PowerShell use `mkdir models\llm, models\whisper, models\piper, models\vad`.

---

### 1. LLM (intent parsing) — required

GGUF format. Herald loads it via `llama-cpp-python`. Any of these work — pick **one** based on your hardware.

| Model | Size | Speed (CPU) | JSON quality | Recommended for |
|---|---|---|---|---|
| **Qwen 2.5 1.5B Instruct** `Q4_K_M` | ~0.9 GB | fastest | good | default, low-end laptops |
| **Llama 3.2 1B Instruct** `Q4_K_M` | ~0.8 GB | fast | decent | fallback, English-heavy |
| **Phi 3.5 mini Instruct** `Q4_K_M` | ~2.4 GB | slower | excellent | if you have GPU or ≥16 GB RAM |

Download into `models/llm/`:

```bash
# Default — Qwen 2.5 1.5B (matches the default config)
curl -L -o models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

# Alternative — Llama 3.2 1B
curl -L -o models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf

# Alternative — Phi 3.5 mini (larger, higher JSON fidelity)
curl -L -o models/llm/Phi-3.5-mini-instruct-Q4_K_M.gguf \
  https://huggingface.co/bartowski/Phi-3.5-mini-instruct-GGUF/resolve/main/Phi-3.5-mini-instruct-Q4_K_M.gguf
```

Then set the filename (without `.gguf`) in `config.toml`:

```toml
[llm]
model = "qwen2.5-1.5b-instruct-q4_k_m"
```

Herald auto-resolves `models/llm/{model}.gguf` ([src/herald/config.py:91-95](src/herald/config.py#L91-L95)).

---

### 2. Speech-to-text (Whisper) — required

Herald ships with **faster-whisper** (CTranslate2, ~4× faster than whisper.cpp on CPU) and a pywhispercpp fallback.

**Option A — Let faster-whisper auto-download (easiest).** The first run pulls the model into `~/.cache/huggingface/hub/`. No manual download needed; just set the name in config:

```toml
[stt]
model = "small"        # multilingual (en + es)
# model = "small.en"   # English only, slightly faster
# model = "base.en"    # lighter, lower accuracy
```

Sizes: `tiny` ~75 MB • `base` ~150 MB • `small` ~500 MB • `medium` ~1.5 GB.

**Option B — Manual download for whisper.cpp fallback.** If you prefer the whisper.cpp path (ggml format), drop a `.bin` into `models/whisper/` and Herald picks it up as `ggml-{model}.bin` ([src/herald/config.py:67-71](src/herald/config.py#L67-L71)):

```bash
# small multilingual (recommended)
curl -L -o models/whisper/ggml-small.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin

# base english-only
curl -L -o models/whisper/ggml-base.en.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin
```

**Option C — Pre-download the CTranslate2 directory for offline use.** Point `stt.model_path` at it:

```bash
pip install "huggingface_hub[cli]"
huggingface-cli download Systran/faster-whisper-small --local-dir models/whisper/small
```

```toml
[stt]
model_path = "models/whisper/small"
```

---

### 3. Text-to-speech (Piper) — required if TTS enabled

Piper voices ship as an `.onnx` + `.onnx.json` pair. Place **both** files in `models/piper/` — Herald auto-discovers the first `.onnx` in that folder ([src/herald/feedback/tts.py:116-133](src/herald/feedback/tts.py#L116-L133)).

Browse voices: <https://huggingface.co/rhasspy/piper-voices/tree/main>

Recommended English voices:

```bash
# en_GB Alan (medium) — natural British male voice
curl -L -o models/piper/en_GB-alan-medium.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx
curl -L -o models/piper/en_GB-alan-medium.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/en_GB-alan-medium.onnx.json

# en_US Lessac (high) — very clear, slower
curl -L -o models/piper/en_US-lessac-high.onnx \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/high/en_US-lessac-high.onnx
curl -L -o models/piper/en_US-lessac-high.onnx.json \
  https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/high/en_US-lessac-high.onnx.json
```

Spanish voices (pair them the same way — grab both `.onnx` and `.onnx.json`):

```
es_ES-sharvard-medium    # Spain
es_MX-claude-high        # Mexico
```

If the `piper` Python API is missing, Herald falls back to the CLI binary. Download it from <https://github.com/rhasspy/piper/releases>, extract, and point to it in config:

```toml
[tts]
engine = "piper"
piper_binary_path = "C:/tools/piper/piper.exe"
```

To disable TTS entirely:

```toml
[tts]
engine = "pyttsx3"     # Windows SAPI5 fallback — no model needed
# engine = "none"      # silent mode
```

---

### 4. Voice Activity Detection (Silero VAD) — auto-downloaded

The `silero-vad` package downloads the PyTorch JIT model automatically on first use. No action required.

For a fully offline install, drop the ONNX version in `models/vad/silero_vad.onnx`:

```bash
curl -L -o models/vad/silero_vad.onnx \
  https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
```

Disable VAD and fall back to energy-based silence detection if you need a zero-dependency path:

```toml
[vad]
engine = "energy"
```

---

### 5. Wake word (OpenWakeWord) — auto-downloaded + custom training

OpenWakeWord fetches its base ONNX models (melspectrogram + embedding) automatically on first launch via `openwakeword.utils.download_models()` ([src/herald/activation/wake_word.py:39](src/herald/activation/wake_word.py#L39)). These cache inside the `openwakeword` package directory.

Herald's default wake word is **"Biwen"**, which is a **custom-trained** classifier not bundled with OpenWakeWord. You have two options:

**A. Use a built-in wake word** — switch the config to one of OpenWakeWord's pre-trained models (`alexa`, `hey_jarvis`, `hey_mycroft`, `hey_rhasspy`):

```toml
[activation]
wake_word = "hey_jarvis"
```

**B. Train your own "Biwen" classifier** — follow the full guide in [docs/WAKE-WORD-TRAINING-GUIDE.md](docs/WAKE-WORD-TRAINING-GUIDE.md). Training uses 100% synthetic TTS audio and runs on a free Colab GPU in ~1–2 hours. Drop the resulting `.onnx` into OpenWakeWord's models directory.

You can also skip the wake word entirely and rely on push-to-talk:

```toml
[activation]
mode = "push_to_talk"
push_to_talk_key = "ctrl+shift+h"
```

---

## Configuration

```bash
# Copy the template
cp config.example.toml config.toml       # Linux/macOS
copy config.example.toml config.toml     # Windows
```

Key knobs in [config.example.toml](config.example.toml):

- `[general] language` — `"en"` or `"es"`
- `[activation] mode` — `"wake_word"` • `"push_to_talk"` • `"both"`
- `[stt] model` — whisper model name (`small`, `base.en`, …)
- `[llm] model` — filename of the GGUF in `models/llm/` (no extension)
- `[llm] n_gpu_layers` — `0` for CPU, `-1` to offload everything to GPU
- `[tts] engine` — `"piper"` • `"pyttsx3"` • `"none"`

Herald reads `config.toml` from the repo root. A user-level config at `~/.herald/config.toml` also works if you prefer to keep it out of the project.

---

## Running

```bash
python -m herald
```

On startup Herald preloads every model (Whisper + LLM + VAD + TTS). Expect ~10–30 seconds of initialization depending on your disk and model sizes. Once it prints `orchestrator.ready`, say **"Biwen"** (or press your push-to-talk key) and speak your command.

Dry-run a single command without audio:

```bash
python demo.py "open chrome"
python demo_wakeword.py          # interactive wake-word test harness
```

---

## Project structure

```
src/herald/          — Core engine: orchestrator, audio pipeline, config, intent parser
plugins/             — Built-in action plugins (open app, launch URL, system control, …)
routines/            — Composite routines (e.g. "ready to work")
assets/sounds/       — Feedback SFX (.wav)
docs/                — Architecture spec and wake-word training guide
tests/               — pytest suite
models/              — ML models (gitignored — download manually, see above)
```

---

## Phases

1. **Phase 1 (current)** — Voice commands: wake word + push-to-talk + Whisper STT + LLM intent + Piper TTS
2. **Phase 2** — Sound classification: claps, whistles, snaps as triggers
3. **Phase 3** — Gesture recognition via webcam

---

## License

MIT
