# SPEC-HERALD-PERF-OPT: Latency Optimization for Sub-2-Second Response

**Author:** Bruno Goffredo  
**Date:** 2026-04-05  
**Status:** Draft v3 (final)  
**Priority:** P0 — Critical path to production-grade UX  
**Review iteration:** 3 (final — addressing remaining feedback from round 2 reviews)

---

## 1. Overview & Goals

### Problem Statement

Herald's MVP pipeline achieves functional voice command execution, but the end-to-end latency (wake word detection to first audible response) is unacceptable for a competitive voice assistant. **Current latencies are estimated** (formal baseline measurement is part of this spec — see Section 10.1):

- **Cold start (first command):** ~7-10s (model loading dominates)
- **Warm (models loaded):** ~3-5s
- **Siri/Google Assistant baseline:** 1.5-2.5s

### Critical Constraint: Shared GPU

The host machine's AMD Radeon RX 6800 XT (16GB VRAM) is shared with gaming. When a game is running, GPU utilization sits at ~95%. **Herald MUST NOT compete for GPU resources.** This means:

- Herald's inference pipeline must be **CPU-first by default**
- GPU offloading is **opportunistic only** — used when GPU is idle (Phase 2, out of scope for this spec)
- All latency targets must be achievable on **CPU alone**
- Herald runs at `BELOW_NORMAL_PRIORITY_CLASS` with bounded thread count

### Latency Targets

**Important:** Targets are validated against real-world CPU throughput benchmarks (see rationale in each AD). The LLM target uses a dual strategy: regex fast-path for simple commands (~60% of usage) and a smaller 1.5B model for complex commands.

| Metric | Current (est.) | Target | Technique |
|--------|---------------|--------|-----------|
| Cold start | 7-10s | **Eliminated** (always warm) | AD-1 |
| VAD silence detection | 1500ms | **700ms** | AD-3 (Silero VAD) |
| STT transcription (3s audio) | 800ms-2s | **< 500ms** | AD-8 (faster-whisper small int8) |
| Intent: simple command | 500ms-1.5s | **< 10ms** | AD-9 (regex fast-path, NO LLM) |
| Intent: complex command | 500ms-1.5s | **< 800ms** | AD-5 (Qwen2.5-1.5B Q4, GBNF) |
| TTS first audio | 300-500ms | **< 50ms** (cached) / **< 150ms** (live) | AD-4 (Piper TTS) |
| **E2E: simple command (p50/p90)** | 3-5s | **< 1.2s / < 1.5s** | After 700ms silence |
| **E2E: complex command (p50/p90)** | 3-5s | **< 1.7s / < 2.0s** | After 700ms silence |
| **Perceived latency** | 3-5s | **< 1.5s** | Streaming LLM→TTS |

### Non-Goals

- Streaming/chunked STT during recording (complexity too high for marginal gain)
- GPU-mandatory features (everything must work on CPU)
- Multi-language simultaneous detection (single language per session)
- Phase 2: GPU opportunism (separate spec)

---

## 2. Architecture Decisions

### AD-1: Always-Warm Model Strategy (replaces lazy loading)

**Decision:** Load STT, LLM, and TTS models at Herald startup and keep them in **CPU RAM permanently**. Never unload.

**Rationale:**
- Cold model loading takes 2-5s — the single biggest latency contributor
- CPU RAM cost: ~500MB (STT) + ~1GB (LLM 1.5B) + ~60MB (TTS) = ~1.6GB
- Modern systems have 16-32GB RAM; 1.6GB is acceptable for a 24/7 assistant
- The current warm timeout (5 min → unload → reload on `orchestrator.py:298-310`) causes unpredictable cold starts

**Impact on config:**
- `resources.warm_timeout_s` and `resources.model_load_timeout_s` become **deprecated** (kept but ignored when `preload_on_startup=True`). This avoids breaking existing config files — Pydantic `extra="ignore"` is NOT needed since the fields still exist.
- Add `resources.preload_on_startup: bool = True`
- Add `resources.startup_timeout_s: int = 60` (hard timeout if model loading hangs due to corrupt file)

**Startup failure behavior:** If STT or LLM fails to load within the timeout (corrupt model, OOM, missing file):
1. Log the error with full traceback
2. Enter **degraded mode**: wake word + TTS "Modelo no disponible, verifica la instalacion"
3. Herald stays running (wake word still works) but all commands return an error message
4. If TTS also fails to load: fall back to print-only mode
5. Never crash silently — always inform the user what went wrong

**Impact on orchestrator:**
- `run()` calls `load()` for STT and LLM before entering main loop (blocking, with progress logging)
- When `preload_on_startup=True`: remove WARM state, `_warm_countdown()`, `_unload_models()`, `_enter_warm()`
- When `preload_on_startup=False`: preserve existing warm timeout behavior (rollback path)
- Remove `_load_futures` and `_loader` ThreadPoolExecutor (no more lazy loading)

### AD-2: GPU-Aware Adaptive Inference (Phase 2 — Deferred)

**Decision:** Deferred to a separate spec. Phase 1 is CPU-only.

**Rationale:** Achieving <2s on CPU alone is the prerequisite. GPU is a bonus optimization once CPU targets are met. Designing dual-model (CPU+GPU) architecture before validating CPU performance would be premature.

**Phase 2 will cover:** DXGI-based VRAM query via `ctypes` (IDXGIAdapter3::QueryVideoMemoryInfo) on Windows, single-model reloading strategy (not dual instances — too much RAM), and automatic GPU→CPU fallback.

### AD-3: Silero VAD Replaces Energy-Based VAD

**Decision:** Replace the RMS energy-based `SilenceDetector` (`audio/vad.py:12-48`) with Silero VAD v5.

**Rationale:**
- Current VAD uses 1500ms silence threshold with simple RMS energy (`vad.py:22`) — second-biggest latency contributor
- Silero VAD v5 achieves ~96% F1 vs ~70% for energy-based, and detects end-of-speech reliably in ~700ms
- Silero runs on ONNX Runtime (CPU), adding ~2-5% CPU during recording
- Better noise rejection means fewer false "end of speech" triggers

**Integration approach:**
- Silero VAD v5 is distributed as a single ONNX file (~1.8MB). Download it to `~/.herald/models/vad/silero_vad.onnx`
- Use `onnxruntime` directly (already a transitive dependency via `openwakeword`) — NOT the `silero-vad` PyPI package (which doesn't exist as a standalone)
- Maintain `SilenceDetector` as a class alias in `vad.py` pointing to the new implementation (preserves `demo_wakeword.py:38` import)

**Chunk size alignment:** Silero VAD requires 512-sample chunks at 16kHz (32ms). See AD-7 for audio blocksize reduction.

**WASAPI stability note (Windows):** Blocksize 512 at 16kHz (32ms) is at the lower limit of WASAPI shared mode. Implementation MUST verify via `sd.query_devices()` that the minimum supported latency is ≤32ms. If not, fall back to blocksize 1024 (64ms) and batch 2 chunks per Silero call. Log a warning when falling back.

**Config (new `VadConfig`):**
```python
class VadConfig(BaseModel):
    engine: Literal["silero", "energy"] = "silero"
    threshold: float = 0.45           # Speech probability threshold
    min_speech_duration_ms: int = 250  # Ignore noise bursts < 250ms
    min_silence_duration_ms: int = 700 # End-of-speech silence (was 1500ms)
    speech_pad_ms: int = 30            # Pad speech boundaries
```

**Fallback chain:** If Silero ONNX model fails to load → fall back to energy-based VAD with warning log. If `onnxruntime` not installed → same fallback.

### AD-4: Piper TTS Replaces pyttsx3

**Decision:** Replace pyttsx3 (`feedback/tts.py`) with Piper TTS for voice output.

**Rationale:**
- pyttsx3 creates a fresh SAPI5 engine per utterance (`tts.py:19` — workaround for Windows corruption bug), costing ~300-500ms per call
- Piper TTS uses VITS neural models, runs on ONNX Runtime (CPU), ~50-150ms time-to-first-audio
- Piper model size: ~60-100MB

**Windows-specific handling:**
- Piper is invoked via `subprocess.Popen`. On Windows, use `creationflags=subprocess.CREATE_NO_WINDOW` (0x08000000) to prevent console window flash
- Resolve Piper binary path from: (1) `shutil.which("piper")`, (2) virtualenv Scripts directory, (3) config override `tts.piper_binary_path`
- If Piper binary not found → log warning, fall back to pyttsx3
- If pyttsx3 also not available → fall back to print-only (no audio feedback)

**Pre-cached phrases:**
- On startup, pre-synthesize common phrases ("Listo", "No entendi", "Cancelado", "Confirmado", "Bloqueado", "Hubo un error", "Un momento") to WAV files in `~/.herald/cache/tts/`
- Playback of pre-cached phrases via `sounddevice.play()` is ~5-10ms (no Piper invocation)
- Cache is invalidated when TTS model or config changes (store hash of model path + rate in cache metadata)

**TTS Queue (thread safety):**
- Replace the current per-utterance `threading.Thread` pattern (`tts.py:43-52`) with a dedicated `TTSQueue`: a single worker thread consuming from a `queue.Queue`
- This prevents race conditions when streaming LLM→TTS sends multiple sentences rapidly
- Queue order guarantees sentences play in correct sequence

**Model selection:**
- Language-conditioned: if `config.general.language == "es"` → use Spanish voice model
- English: `en_US-lessac-medium` (~60MB, 22050Hz) — verified available in Piper releases
- Spanish: **TBD — must be verified before Phase C implementation.** Candidates: `es_ES-davefx-medium`, `es_MX-ald-medium`, `es_ES-sharvard-medium`, `es_ES-mls_10246-low`. Run `piper --list-voices` or check [Piper voice samples](https://rhasspy.github.io/piper-samples/) to confirm. If no acceptable Spanish voice exists, fall back to pyttsx3 for Spanish only.
- Models stored in `~/.herald/models/tts/`

**Fallback chain:** Piper → pyttsx3 → print-only (no TTS).

### AD-5: Smaller LLM for CPU + GBNF Grammar

**Decision:** Replace Phi-3 3.8B Q4 with **Qwen2.5-1.5B-Instruct Q4_K_M** (~0.9GB) as the default CPU model, and implement GBNF grammar-constrained generation.

**Rationale (critical fix from v1 review):**

The v1 spec proposed Phi-3 3.8B Q4 with a <400ms target on CPU. This is **physically impossible**:
- Phi-3 3.8B Q4 on a Ryzen CPU: ~15-25 tokens/second
- JSON intent output is ~30-60 tokens
- 30 tokens ÷ 20 tok/s = **1.5 seconds** — just for generation, excluding prefill

**Qwen2.5-1.5B-Instruct Q4_K_M** achieves:
- ~40-60 tokens/second on CPU (Ryzen 5800X class)
- TTFT (time to first token): ~100-200ms
- 30 tokens ÷ 50 tok/s = **~600ms** for full generation
- With GBNF grammar reducing output to ~20-30 tokens: **~400-600ms**

This is still above the ideal, which is why AD-9 (regex fast-path) is essential — it handles ~60% of commands without LLM at all.

**Context window reduction:** `n_ctx` from 4096 to 2048. Voice commands are short (~20 words). The system prompt is ~800 tokens. 2048 is more than sufficient.

**Max tokens reduction:** From 256 to 100. JSON intent output is 20-60 tokens max. Reducing `max_tokens` bounds worst-case generation time.

**GBNF grammar:**
```gbnf
root ::= "{" ws "\"action\"" ws ":" ws action-value ws "," ws "\"params\"" ws ":" ws params-object ws "}"

action-value ::= action-name
params-object ::= "{" ws "}" | "{" ws param-pair (ws "," ws param-pair)* ws "}"
param-pair ::= string ws ":" ws param-value
param-value ::= string | number | boolean | null-value | array
string ::= "\"" ([^"\\] | "\\" .)* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
boolean ::= "true" | "false"
null-value ::= "null"
array ::= "[" ws "]" | "[" ws param-value (ws "," ws param-value)* ws "]"
ws ::= [ \t\n]*
```

**`action-name` is generated dynamically** from `PluginRegistry.list_actions()` at startup. When plugins are discovered, the grammar's `action-name` rule is rebuilt:
```python
def build_grammar(registry: PluginRegistry) -> str:
    actions = registry.list_actions() + ["unknown"]
    action_alts = " | ".join(f'"\\"{a}\\""' for a in actions)
    return GRAMMAR_TEMPLATE.replace("{{ACTION_ALTS}}", action_alts)
```
This ensures new plugins automatically get grammar support.

**`_parse_json` retained:** The `_parse_json` fallback in `parser.py:114-154` is NOT removed. It remains as a safety net for:
1. The streaming/free-form path (AD-6, `answer_question`)
2. When `use_grammar=False` (rollback flag)
3. Edge cases where grammar + model produce malformed output

**KV cache reuse (prompt caching):** The system prompt is identical across calls. `llama-cpp-python` caches the KV state of the system prompt automatically when the `Llama` object is kept alive (which it is, due to AD-1). This saves ~100-200ms of prefill on subsequent calls. No code change needed — it's automatic with always-warm models.

### AD-6: Streaming LLM-to-TTS Pipeline

**Decision:** Stream LLM output tokens to TTS in sentence-sized chunks for `answer_question` responses.

**Applies to:** Only `answer_question` action. For all other actions, the LLM produces a short JSON intent and TTS says a precached "Listo" — no streaming needed.

**Two-pass approach (resolves GBNF+streaming incompatibility):**
1. **Pass 1 (GBNF, non-streaming):** Parse the transcript with grammar to determine action type. If action is NOT `answer_question`, execute normally.
2. **Pass 2 (free-form, streaming):** If action IS `answer_question`, make a SECOND LLM call with a simplified prompt ("Answer this briefly: {question}") using streaming WITHOUT grammar. Stream tokens to TTSQueue via sentence buffer.

**Sentence buffer logic:**
```python
sentence_buffer = ""
for token in llm.create_chat_completion(messages=[...], stream=True):
    text = token["choices"][0]["delta"].get("content", "")
    sentence_buffer += text
    # Flush on sentence boundary or length limit
    if text.rstrip().endswith((".", "!", "?")) or len(sentence_buffer) > 150:
        tts_queue.put(sentence_buffer.strip())
        sentence_buffer = ""
# Flush remainder
if sentence_buffer.strip():
    tts_queue.put(sentence_buffer.strip())
```

**Heuristic fallback:** If pass 1 returns `unknown` and the transcript contains interrogative words ("cuanto", "que es", "por que", "how", "what", "why"), force pass 2 as `answer_question`. This catches cases where the grammar-constrained LLM fails to classify a question.

**Cost:** Two LLM calls for `answer_question` commands. But the first call (intent detection via grammar) is ~20-30 tokens (~400ms), and the second call streams so the user hears audio within ~300ms of generation start. Net perceived latency is lower despite the double call.

### AD-7: Audio Capture Blocksize Reduction

**Decision:** Reduce audio capture blocksize from 2048 to 512 samples (128ms → 32ms).

**WASAPI stability:** See AD-3 for fallback to 1024 if WASAPI doesn't support 512.

**Lock contention mitigation:** With 4x more frequent callbacks, the `threading.Lock` in `capture.py:42` becomes a concern. The callback (`capture.py:86-103`) acquires the lock for every chunk write.

**Solution:** Replace `threading.Lock` + `list` with `queue.SimpleQueue` for the recording buffer. `SimpleQueue` is explicitly thread-safe across all Python implementations (not GIL-dependent), has no maximum size, and `put_nowait()` / `get_nowait()` are non-blocking.

```python
import queue

# Callback (hot path — no lock needed):
if self._recording:
    self._record_buffer.put_nowait(chunk)

# stop_recording():
self._recording = False  # 1. Stop writes FIRST
chunks = []              # 2. Drain the queue
while not self._record_buffer.empty():
    try:
        chunks.append(self._record_buffer.get_nowait())
    except queue.Empty:
        break
return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)
```

**Sequence is critical:** Set `self._recording = False` BEFORE draining. This prevents the callback from writing to the queue while we read from it. The flag assignment is atomic in Python (single bytecode instruction).

The `start_recording()` method clears the queue and sets `_recording = True`. A lightweight `threading.Lock` guards the start/stop transitions (infrequent, not on hot path), but the callback itself never acquires a lock.

**Runtime constraint:** This implementation is safe on CPython, PyPy, and free-threaded Python 3.13+ (SimpleQueue is explicitly thread-safe per PEP).

**Pre-buffer adjustment:** At blocksize 512, pre-buffer of 0.5s needs `16000 * 0.5 / 512 = 15.6 → 16 blocks` (was 4 blocks at 2048).

**Add `blocksize` to AudioConfig:**
```python
class AudioConfig(BaseModel):
    input_device: str = "default"
    sample_rate: int = 16000
    silence_timeout_ms: int = 1500  # Deprecated when using Silero VAD
    blocksize: int = 512  # New: audio chunk size in samples
```

### AD-8: Force Language in Whisper + Model Upgrade

**Decision:** Always pass the configured language to Whisper, and upgrade default model from `base.en` to `small` (multilingual).

**Language note (critical fix from v1):** The v1 spec proposed `small.en` (English-only). However, Herald's primary user speaks Spanish (`config.general.language = "es"` in `demo_wakeword.py:82`). Using `small.en` would **break Spanish transcription**. The correct model is `small` (multilingual), which handles both English and Spanish. When the language is forced via config, Whisper skips auto-detection (~100-200ms savings) regardless of whether the model is `.en` or multilingual.

**Performance:** `faster-whisper small int8` on a Ryzen CPU for 3s audio: ~400-600ms (validated against published CTranslate2 benchmarks). This meets the <500ms target for typical command-length audio.

**Additional STT optimizations:**
- `beam_size=1` (greedy decoding — already set in `whisper.py:105`, confirmed)
- `vad_filter=True` (already set in `whisper.py:106` — uses Silero VAD internally to trim silence from audio before transcription, reducing input length and saving ~50-100ms)
- `condition_on_previous_text=False` (disable cross-segment conditioning, saves ~10% processing time)
- `word_timestamps=False` (skip timestamp computation, saves ~10%)

These combined optimizations bring p90 STT latency to ~350-500ms for 3s audio, providing margin for the E2E budget.

**`faster-whisper` added to dependencies:** Currently it's used conditionally (`whisper.py:49`) but not in `pyproject.toml`. It must be added as a core dependency since it's the primary backend.

**Model format note:** `faster-whisper` uses CTranslate2 format, NOT GGML `.bin` files. Models are stored as directories (e.g., `~/.herald/models/whisper/small/` containing `model.bin`, `vocabulary.json`, `tokenizer.json`, etc.). When specifying `model="small"`, faster-whisper auto-downloads or loads from its cache at `~/.cache/huggingface/hub/`. To use a local directory, set `model_path` to the directory path.

**CPU thread configuration:** `n_threads` should be set to the number of **physical** cores (not hyperthreaded). Default to 4 for typical 8-core/16-thread Ryzen. Note: STT and LLM run sequentially, so the same 4 threads are reused (no contention).

### AD-9: Regex Fast-Path for Simple Commands (NEW — Critical)

**Decision:** Implement a keyword/regex matcher that resolves ~60% of voice commands **without invoking the LLM at all**.

**Rationale (critical addition from v1 review):**

Commands like "abrir Chrome", "pausar", "siguiente cancion", "subir volumen" are deterministic — they always map to the same action+params. Running a 1.5B-parameter LLM to figure out that "pausar" means `{"action": "media_control", "params": {"command": "pause"}}` is wasteful.

A regex fast-path resolves these in **< 10ms**, completely eliminating the LLM bottleneck for the majority of commands.

**Implementation:**
```python
# src/herald/intent/fast_path.py

import re
from herald.intent.parser import ParsedIntent

# Ordered list of (pattern, action, params_factory)
FAST_PATH_RULES: list[tuple[re.Pattern, str, Callable[[re.Match], dict]]] = [
    # Media control
    (re.compile(r"^(pausa|pause)$", re.I),
     "media_control", lambda m: {"command": "pause"}),
    (re.compile(r"^(reproducir|play|pon musica|pon música)$", re.I),
     "media_control", lambda m: {"command": "play"}),
    (re.compile(r"^(siguiente|next|siguiente cancion|siguiente canción)$", re.I),
     "media_control", lambda m: {"command": "next"}),
    (re.compile(r"^(anterior|previous)$", re.I),
     "media_control", lambda m: {"command": "previous"}),
    (re.compile(r"^(sube el volumen|volume up|subir volumen)$", re.I),
     "media_control", lambda m: {"command": "volume_up"}),
    (re.compile(r"^(baja el volumen|volume down|bajar volumen)$", re.I),
     "media_control", lambda m: {"command": "volume_down"}),
    (re.compile(r"^(silenciar|mute|mutear)$", re.I),
     "media_control", lambda m: {"command": "mute"}),
    
    # Open app (common apps)
    (re.compile(r"^abr[ií]r?\s+(.+)$", re.I),
     "open_app", lambda m: {"app_name": m.group(1).strip().lower()}),
    (re.compile(r"^open\s+(.+)$", re.I),
     "open_app", lambda m: {"app_name": m.group(1).strip().lower()}),
    
    # Spotify (explicit artist/song)
    (re.compile(r"^(?:reproducir|pon|play)\s+(.+?)(?:\s+en\s+spotify)?$", re.I),
     "spotify_search", lambda m: {"query": m.group(1).strip()}),
    
    # Timer
    (re.compile(r"^timer?\s+(\d+)\s*(minutos?|minutes?|segundos?|seconds?)$", re.I),
     "set_timer", lambda m: {
         "duration_seconds": int(m.group(1)) * (60 if "min" in m.group(2).lower() else 1),
         "label": "Timer"
     }),
    
    # Web search / URL
    (re.compile(r"^(?:buscar?|search)\s+(.+)$", re.I),
     "web_search", lambda m: {"query": m.group(1).strip()}),
]

def try_fast_path(transcript: str) -> ParsedIntent | None:
    """Try to resolve intent via regex. Returns None if no match (fall through to LLM)."""
    text = transcript.strip()
    for pattern, action, params_fn in FAST_PATH_RULES:
        match = pattern.match(text)
        if match:
            return ParsedIntent(action=action, params=params_fn(match))
    return None
```

**Integration in orchestrator:**
```python
# Try fast path first (< 10ms)
intent = try_fast_path(transcript)
if intent is None:
    # Fall through to LLM (400-800ms)
    intent = await asyncio.to_thread(self._intent.parse, transcript)
```

**Benefits:**
- ~60% of commands resolved in <10ms (zero LLM cost)
- Remaining ~40% (ambiguous commands, questions, shell commands) still use LLM
- Fast-path rules are auditable, predictable, and easily extensible
- No risk of LLM hallucination for simple commands

**Rule ordering is critical:** Rules are evaluated top-to-bottom, first match wins. Media control rules ("reproducir" alone) MUST come before Spotify rules ("reproducir {query}") because exact-match anchored patterns take priority over capture groups. Tests MUST cover overlap cases (e.g., "reproducir" vs "reproducir Metallica"). Reordering rules without tests is a bug.

**Why not 100% regex?** Commands like "cuánto es 5+3" (answer_question), "escribi hola mundo en notepad" (type_text with parsing), and "eliminar archivo test.txt" (shell_command) require NLU that regex can't handle reliably.

---

## 3. Data Model Changes

No database changes. Herald has no persistent data store.

**Config model changes (complete):**

```python
class ResourceConfig(BaseModel):
    preload_on_startup: bool = True
    startup_timeout_s: int = 60        # Hard timeout for model loading at startup
    # Deprecated (kept for backwards compat, ignored when preload_on_startup=True):
    warm_timeout_s: int = 300
    model_load_timeout_s: int = 30

class AudioConfig(BaseModel):
    input_device: str = "default"
    sample_rate: int = 16000
    blocksize: int = 512               # NEW: audio chunk size (was hardcoded 2048)
    silence_timeout_ms: int = 1500     # Deprecated when vad.engine="silero"

class VadConfig(BaseModel):            # NEW
    engine: Literal["silero", "energy"] = "silero"
    threshold: float = 0.45
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 700
    speech_pad_ms: int = 30

class SttConfig(BaseModel):
    model: str = "small"               # Changed from "base.en" — multilingual for Spanish support
    model_path: str = ""
    gpu: bool = False                  # Changed default: CPU-first
    n_threads: int = 4                 # Changed from 2: use half of physical cores
    # ... resolve_model_path() unchanged

class LlmConfig(BaseModel):
    model: str = "qwen2.5-1.5b-instruct-q4_k_m"  # Changed from phi-3-mini-4k
    model_path: str = ""
    gpu: bool = False                  # Changed default: CPU-first
    temperature: float = 0.1
    max_tokens: int = 100              # Changed from 256
    n_gpu_layers: int = 0              # Changed from -1: CPU-first
    n_ctx: int = 2048                  # Changed from 4096
    n_threads: int = 4                 # Changed from 2
    use_grammar: bool = True           # NEW: enable GBNF
    use_fast_path: bool = True         # NEW: enable regex fast-path
    stream_to_tts: bool = True         # NEW: enable streaming for answer_question

class TtsConfig(BaseModel):           # NEW
    engine: Literal["piper", "pyttsx3", "none"] = "piper"
    piper_model: str = ""              # Auto-resolved based on language
    piper_binary_path: str = ""        # Override for Piper executable location
    piper_speaker: int = 0
    rate: float = 1.0
    precached_phrases: list[str] = Field(default_factory=lambda: [
        "Listo", "No entendi", "Cancelado", "Confirmado",
        "Bloqueado", "Hubo un error", "Un momento",
    ])

class HeraldConfig(BaseModel):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    activation: ActivationConfig = Field(default_factory=ActivationConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)        # NEW
    stt: SttConfig = Field(default_factory=SttConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    resources: ResourceConfig = Field(default_factory=ResourceConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)        # NEW
    permissions: PermissionsConfig = Field(default_factory=PermissionsConfig)
```

---

## 4. API Contracts

Herald has no external API. Internal component interfaces change as follows:

### SilenceDetector → VoiceActivityDetector

**Before:**
```python
class SilenceDetector:
    def feed(self, audio_chunk: np.ndarray) -> bool: ...
    def reset(self) -> None: ...
```

**After:**
```python
class VoiceActivityDetector:
    def __init__(self, config: VadConfig) -> None: ...
    def load(self) -> None:  # Load ONNX model (Silero) or no-op (energy)
    def feed(self, audio_chunk: np.ndarray) -> bool:  # Same interface
    def reset(self) -> None: ...
    def is_speech(self, audio_chunk: np.ndarray) -> float:  # Raw probability [0,1]

# Backwards-compat alias (preserves demo_wakeword.py:38 import):
SilenceDetector = VoiceActivityDetector
```

### TTS Interface

**Before:**
```python
def speak(text: str) -> None: ...      # Module-level, non-blocking
def speak_and_wait(text: str) -> None: ...  # Module-level, blocking
```

**After:**
```python
class TTSEngine:
    def speak(self, text: str) -> None: ...       # Non-blocking, queued
    def speak_and_wait(self, text: str) -> None: ... # Blocking
    def precache(self, phrases: list[str]) -> None: ...
    def stop(self) -> None: ...                    # Cancel current + flush queue

# Module-level wrappers preserved for backwards compatibility:
def speak(text: str) -> None: _engine.speak(text)
def speak_and_wait(text: str) -> None: _engine.speak_and_wait(text)
```

### IntentParser Changes

```python
class IntentParser:
    def parse(self, transcript: str) -> ParsedIntent: ...  # Now uses GBNF grammar
    def parse_streaming(self, transcript: str) -> Generator[str, None, None]: ...  # NEW
    def update_grammar(self, registry: PluginRegistry) -> None: ...  # NEW: rebuild GBNF
```

### New: FastPathMatcher

```python
def try_fast_path(transcript: str) -> ParsedIntent | None: ...
```

---

## 5. Component Changes

### 5.1 Files Modified

| File | Change | Description |
|------|--------|-------------|
| `config.py` | MOD | Add VadConfig, TtsConfig; modify ResourceConfig, AudioConfig, SttConfig, LlmConfig, HeraldConfig |
| `audio/capture.py` | MOD | Configurable blocksize (default 512); lock-free deque for recording buffer |
| `audio/vad.py` | MOD | Replace energy-based with Silero VAD v5; keep SilenceDetector as alias |
| `stt/whisper.py` | MOD | Default model `small`; ensure language always passed; n_threads=4 |
| `intent/parser.py` | MOD | GBNF grammar support; dynamic grammar from plugins; streaming; reduced context |
| `intent/prompts.py` | MOD | Minor: ensure system prompt stays within context budget |
| `feedback/tts.py` | MOD | Replace pyttsx3 with Piper TTS + TTSQueue + precaching; fallback chain |
| `feedback/manager.py` | MOD | Initialize TTS engine with config; precache on startup |
| `orchestrator.py` | MOD | Always-warm; simplified state machine; fast-path integration; streaming |
| `demo_wakeword.py` | MOD | Use VoiceActivityDetector; use new config defaults; use fast-path |
| `pyproject.toml` | MOD | Add faster-whisper, onnxruntime to deps; add piper-tts to optional |
| `config.example.toml` | MOD | Add vad, tts sections; update defaults |

### 5.2 Files Created

| File | Description |
|------|-------------|
| `src/herald/intent/fast_path.py` | Regex fast-path matcher for simple commands |
| `src/herald/intent/grammar.py` | GBNF grammar template + dynamic builder from PluginRegistry |
| `src/herald/feedback/tts_piper.py` | Piper TTS engine with subprocess streaming + precache |
| `src/herald/feedback/tts_queue.py` | TTSQueue: single-worker thread consuming from queue.Queue |
| `benchmarks/latency_bench.py` | Benchmark script for measuring pipeline latency |
| `benchmarks/baseline.py` | Baseline measurement script (run BEFORE optimizations) |

---

## 6. Implementation Plan — Ordered by Impact

### Phase 0: Baseline Measurement (MUST run first)

**0.1 Instrument current pipeline**
- Add `time.perf_counter()` instrumentation to `demo_wakeword.py` at each stage
- Run 20 commands (10 simple, 10 complex) and record p50/p90/p99 for each stage
- Document results in `benchmarks/BASELINE-RESULTS.md`
- This establishes ground truth for all optimization targets
- Estimated time: 1-2 hours

### Phase A: Eliminate Cold Start (Impact: -5 to -8s)

**A1. Always-warm model loading**
- Modify `orchestrator.py`: load STT + LLM in `run()` before main loop (with startup timeout)
- Conditionally remove warm timeout/unload logic based on `preload_on_startup`
- Preserve rollback path (`preload_on_startup=False` restores warm behavior)
- Estimated time: 1-2 hours

### Phase B: Faster VAD (Impact: -800ms)

**B1. Integrate Silero VAD v5**
- Download Silero ONNX model to `~/.herald/models/vad/`
- Create `VoiceActivityDetector` class using `onnxruntime.InferenceSession`
- Maintain `SilenceDetector` alias; energy-based fallback if ONNX fails
- Estimated time: 2-3 hours

**B2. Reduce audio blocksize**
- Make blocksize configurable in `AudioConfig`
- Default to 512; verify WASAPI support; fallback to 1024 with warning
- Switch recording buffer from locked list to lock-free deque
- Update pre-buffer calculation (16 blocks at 512)
- Estimated time: 1-2 hours

### Phase C: Faster TTS (Impact: -300ms + quality)

**C1. Piper TTS integration**
- Create `PiperTTS` class with subprocess + `CREATE_NO_WINDOW`
- Implement streaming PCM playback via sounddevice
- Pre-cache common phrases to WAV files on startup
- TTSQueue with single worker thread
- Fallback chain: Piper → pyttsx3 → none
- Estimated time: 4-5 hours

### Phase D: Faster Intent (Impact: -500ms to -1.5s)

**D1. Regex fast-path matcher**
- Implement `fast_path.py` with rules for all deterministic commands
- Integrate into orchestrator (try fast path → fall through to LLM)
- Estimated time: 2-3 hours

**D2. Smaller LLM + GBNF grammar**
- Change default model to Qwen2.5-1.5B Q4_K_M
- Implement dynamic GBNF grammar builder from PluginRegistry
- Reduce n_ctx to 2048, max_tokens to 100
- Estimated time: 2-3 hours

### Phase E: Streaming LLM→TTS (Impact: -500ms perceived)

**E1. Two-pass streaming for answer_question**
- Add `parse_streaming()` to IntentParser
- Implement two-pass approach: GBNF pass 1 → streaming pass 2 for answers
- Sentence buffer → TTSQueue integration
- Estimated time: 3-4 hours

### Phase Z: Validation

**Z1. Run full benchmark suite**
- Compare against Phase 0 baseline
- Verify all acceptance criteria met
- Document results in `benchmarks/OPTIMIZED-RESULTS.md`
- Estimated time: 2-3 hours

---

## 7. Security Considerations

### No New Attack Surfaces
- Piper TTS: local subprocess, no network, text piped via stdin (not CLI arg)
- Silero VAD: ONNX model, no network
- Regex fast-path: deterministic rules, no user-controlled code execution
- GBNF grammar: constrains LLM output, reducing injection surface

### Maintained Security Properties
- The Commandments (`permission.py`) unchanged
- Shell injection detection unchanged
- No secrets or credentials involved
- `subprocess.Popen` for Piper uses fixed arguments, no shell=True

### Process Cleanup and Signal Handling
- `TTSQueue.stop()` must call `piper_process.terminate()` on any active Piper subprocess to prevent orphaned processes on Windows
- Register `atexit.register(tts_engine.stop)` to clean up on Herald exit
- On `KeyboardInterrupt` (Ctrl+C) during startup model loading: catch and call `shutdown()` gracefully
- The orchestrator's `shutdown()` method must stop TTSQueue, terminate Piper subprocesses, and close audio streams in order

---

## 8. Performance Targets (Detailed Breakdown)

### CPU-Only Target (Gaming Scenario)

| Stage | Budget | Technique |
|-------|--------|-----------|
| Wake word → chime | < 100ms | Already achieved |
| Audio capture latency | < 35ms | Blocksize 512 @ 16kHz |
| VAD silence detection | 700ms | Silero VAD v5 |
| STT transcription (3s audio) | < 500ms | faster-whisper `small` int8, 4 threads, forced language |
| Intent: simple cmd (fast-path) | < 10ms | Regex matching, no LLM |
| Intent: complex cmd (LLM) | < 800ms | Qwen2.5-1.5B Q4, n_ctx=2048, GBNF, ~50 tok/s |
| TTS first audio (cached) | < 50ms | Pre-synthesized WAV via sounddevice |
| TTS first audio (live) | < 150ms | Piper streaming |
| **E2E: simple command (p50/p90)** | **< 1.2s / < 1.5s** | 350-500ms STT + 10ms intent + 50ms TTS |
| **E2E: complex command (p50/p90)** | **< 1.7s / < 2.0s** | 350-500ms STT + 400-800ms intent + 150ms TTS |

### Memory Budget (Always-Warm, CPU-Only)

| Component | CPU RAM |
|-----------|---------|
| Herald process base | ~80MB |
| OpenWakeWord (ONNX) | ~15MB |
| Silero VAD (ONNX) | ~5MB |
| ONNX Runtime overhead | ~50MB |
| faster-whisper `small` int8 | ~500MB |
| Qwen2.5-1.5B Q4_K_M | ~900MB |
| Piper TTS model | ~60MB |
| Precached TTS WAV files | ~5MB |
| **Total** | **~1.6GB** |

Note: Reduced from v1's ~2.9GB thanks to the smaller LLM (1.5B vs 3.8B).

### CPU Thread Budget
- STT inference: 4 threads (half of 8 physical cores)
- LLM inference: 4 threads (same threads, runs after STT completes — sequential, not parallel)
- Audio callback: 1 dedicated PortAudio C thread
- TTS worker: 1 thread (TTSQueue)
- Wake word: 1 thread (part of main loop)
- **Max concurrent CPU-intensive threads: 4** (STT or LLM, never both)

---

## 9. Acceptance Criteria

### AC-1: Cold Start Elimination
- Herald loads all models during startup (blocking, with progress logs)
- Startup timeout of 60s prevents hang on corrupt models
- No model loading after startup when `preload_on_startup=True`
- Rollback: `preload_on_startup=False` restores warm timeout (300s default)

### AC-2: VAD Latency
- End-of-speech detection within 700ms of last speech audio
- False positive rate < 5% in typical home environment
- Fallback to energy-based VAD if Silero fails to load

### AC-3: STT Performance
- Transcription of 3s audio in < 500ms on CPU (p90)
- Supports both English and Spanish (multilingual `small` model)
- Language always forced from config (no auto-detection)

### AC-4: Intent — Fast Path
- Simple commands (open_app, media_control, etc.) resolved in < 10ms
- At least 8 regex patterns covering the most common commands
- Extensible: new patterns can be added without touching LLM code

### AC-5: Intent — LLM
- Complex commands parsed in < 800ms on CPU (p90) with Qwen2.5-1.5B Q4
- GBNF grammar produces valid JSON ≥ 99% of the time
- Grammar is dynamically generated from PluginRegistry
- `_parse_json` fallback handles the remaining edge cases

### AC-6: TTS Performance
- Precached phrases: < 50ms playback
- Live synthesis: < 150ms to first audio
- Fallback chain: Piper → pyttsx3 → print-only

### AC-7: End-to-End Latency
- Simple commands: p50 < 1.2s, p90 < 1.5s (after end of speech)
- Complex commands: p50 < 1.7s, p90 < 2.0s (after end of speech)
- Measured on CPU-only, with real voice input

### AC-8: Resource Boundaries
- CPU during inference: < 50% (4 of 8 cores, below-normal priority)
- CPU idle (listening): < 5%
- VRAM: 0 (CPU-only in Phase 1)
- Total RAM: < 2.0GB

### AC-9: Gaming Compatibility
- Zero GPU usage when `llm.gpu=False` (default)
- No frame drops or stuttering in concurrent games
- Below-normal process priority does not affect gaming

### AC-10: Backwards Compatibility
- All 8 plugins work unchanged
- Existing `config.toml` files load without error (new fields have defaults, deprecated fields kept)
- `SilenceDetector` import alias preserved
- Module-level `speak()` and `speak_and_wait()` preserved
- Permission system unchanged

---

## 10. Latency Measurement & Benchmarking

### 10.1 Baseline Measurement (Phase 0 — REQUIRED)

Before any optimization, instrument the current pipeline:

```python
# Add to demo_wakeword.py, around each stage:
import time

t_wake = time.perf_counter()     # Wake word detected
# ... play_listening() ...
t_chime = time.perf_counter()    # Chime played
# ... record loop ...
t_vad = time.perf_counter()      # VAD: recording stopped (end of speech)
# ... stt.transcribe() ...
t_stt = time.perf_counter()      # STT complete
# ... intent_parser.parse() ...
t_llm = time.perf_counter()      # LLM complete
# ... executor.execute() ...
t_exec = time.perf_counter()     # Action executed
# ... speak_and_wait() ...
t_tts = time.perf_counter()      # TTS complete

print(f"[BENCH] chime={ms(t_chime-t_wake)} "
      f"vad={ms(t_vad-t_chime)} "
      f"stt={ms(t_stt-t_vad)} "
      f"llm={ms(t_llm-t_stt)} "
      f"exec={ms(t_exec-t_llm)} "
      f"tts={ms(t_tts-t_exec)} "
      f"total={ms(t_tts-t_wake)}")
```

**Test matrix:**
- 10 simple commands ("abrir Chrome", "pausar", "siguiente", etc.)
- 10 complex commands ("cuánto es 5+3", "escribi hola en notepad", etc.)
- 3 noise conditions: quiet room, fan on, music in background
- Report: p50, p90, p99 for each stage

### 10.2 Benchmark Script

`benchmarks/latency_bench.py`:
- Feeds pre-recorded WAV files (1s, 3s, 5s, 10s duration) through the pipeline
- Bypasses wake word and audio capture (direct WAV → STT → LLM → TTS)
- Runs 20 iterations per WAV, reports p50/p90/p99 per stage
- Separate runs for: fast-path only, LLM only, LLM+grammar, LLM streaming
- Output: markdown table for easy comparison

### 10.3 Regression Detection

After each phase implementation:
1. Run the benchmark suite
2. Compare against baseline (Phase 0 results)
3. If any metric regresses by >10%: investigate before proceeding
4. Document results in `benchmarks/PHASE-{X}-RESULTS.md`

---

## 11. Dependency Changes

### Core Dependencies (add to `[project.dependencies]`)

```toml
"faster-whisper>=1.0.0",      # Primary STT backend (was optional, now required)
"onnxruntime>=1.17.0",        # Silero VAD + Piper ONNX (already transitive via openwakeword)
```

### Optional Dependencies

```toml
[project.optional-dependencies]
tts = [
    "piper-tts>=1.2.0",       # Neural TTS (preferred)
    "pyttsx3>=2.90",           # SAPI5 fallback
]
```

### Model Downloads

```
~/.herald/models/
  whisper/small/                          # faster-whisper CTranslate2 format (directory)
    ├── model.bin                         # ~466MB
    ├── vocabulary.json
    └── tokenizer.json
  llm/qwen2.5-1.5b-instruct-q4_k_m.gguf  # New default LLM (~900MB, GGUF format)
  vad/silero_vad.onnx                     # Silero VAD v5 (~1.8MB, ONNX format)
  tts/en_US-lessac-medium.onnx            # Piper English voice (~60MB)
  tts/[spanish-voice-TBD].onnx            # Piper Spanish voice (verify availability)
```

**Note:** `faster-whisper` can also auto-download models from HuggingFace to `~/.cache/huggingface/hub/` when given a model name (e.g., `model="small"`). For offline use, pre-download to the local models directory and set `stt.model_path` in config.

### Piper TTS on Windows

**Installation options (in priority order):**
1. `pip install piper-tts` — installs the Python package. Check if `piper` CLI is available via `shutil.which("piper")` or in virtualenv `Scripts/` directory.
2. If CLI not found: download `piper_windows_amd64.zip` from [Piper GitHub Releases](https://github.com/rhasspy/piper/releases), extract, and set `tts.piper_binary_path` in config.
3. **Alternative (no subprocess):** Use `piper-tts` Python API directly via `from piper import PiperVoice` — this avoids subprocess management entirely. Investigate feasibility during Phase C implementation.

**First-run detection:** If Piper is configured (`tts.engine="piper"`) but neither the CLI nor the Python API is available, log a clear message: `"Piper TTS not found. Install with: pip install piper-tts. Falling back to pyttsx3."` Do NOT fail silently.

### Dependency Compatibility

- `onnxruntime`: already a transitive dependency of `openwakeword`. Adding it directly pins the minimum version. Verify no conflict with openwakeword's required version.
- `faster-whisper`: depends on `ctranslate2`. Verify compatibility with Python 3.11+.
- `piper-tts`: Windows support is experimental. Fallback to pyttsx3 is mandatory.

---

## 12. Rollback Strategy

Each optimization has an independent config flag:

| Optimization | Rollback Config | Behavior When Disabled |
|-------------|----------------|----------------------|
| Always-warm models | `resources.preload_on_startup = false` | Restores lazy loading + warm timeout (300s) |
| Silero VAD | `vad.engine = "energy"` | Uses original RMS energy-based VAD |
| Blocksize 512 | `audio.blocksize = 2048` | Reverts to original chunk size |
| Piper TTS | `tts.engine = "pyttsx3"` | Uses original SAPI5 engine |
| GBNF grammar | `llm.use_grammar = false` | Uses free-form LLM + _parse_json recovery |
| Regex fast-path | `llm.use_fast_path = false` | All commands go through LLM |
| Reduced n_ctx | `llm.n_ctx = 4096` | Larger context window |
| Streaming LLM→TTS | `llm.stream_to_tts = false` | Waits for full LLM response before TTS |

**Rollback for `preload_on_startup=false`:** When disabled, the deprecated `warm_timeout_s` and `model_load_timeout_s` fields become active again. The orchestrator re-enables the WARM state, `_warm_countdown()`, and `_unload_models()` logic. This is the full rollback to v1 behavior.

---

## 13. Risk Assessment

| Risk | Prob. | Impact | Mitigation |
|------|-------|--------|------------|
| **LLM latency exceeds 800ms on CPU** | Medium | High | Qwen2.5-1.5B is ~50 tok/s on Ryzen. If slow, try Qwen2.5-0.5B (~100 tok/s) or increase fast-path coverage |
| **Piper TTS not working on Windows** | Medium | Medium | Fallback chain: Piper → pyttsx3 → print-only. Also investigate using Piper's ONNX models directly via onnxruntime (no subprocess) |
| **Silero VAD too aggressive (cuts speech early)** | Medium | High | Tunable `threshold` + `min_silence_duration_ms` in config. Start conservative (0.45, 700ms) |
| **GBNF grammar rejects valid commands** | Low | Medium | `_parse_json` fallback retained. Config flag `use_grammar=false` for rollback |
| **Regex fast-path matches wrong intent** | Low | Medium | Patterns are ordered (first match wins). Complex/ambiguous commands fall through to LLM |
| **WASAPI doesn't support 512 blocksize** | Medium | Low | Automatic fallback to 1024 with warning log |
| **Qwen2.5-1.5B less accurate than Phi-3 3.8B** | Medium | Medium | Benchmark intent accuracy before/after. GBNF grammar compensates by constraining output format |
| **Spanish Piper TTS voice quality poor** | Medium | Medium | Test available voices. Fall back to pyttsx3 for Spanish if quality unacceptable |
| **TTS cache corruption** | Low | Low | Validate WAV header on read; regenerate if invalid or truncated |
| **onnxruntime version conflict with openwakeword** | Low | Medium | Pin `onnxruntime>=1.17.0`; test with openwakeword's required version before merging |
| **Model fails to load at startup (corrupt/OOM)** | Low | High | Degraded mode: log error, inform user via TTS, stay running without inference (see AD-1) |

---

## 14. Test Plan

### Unit Tests

| Component | Tests | What's Verified |
|-----------|-------|----------------|
| `fast_path.py` | 20+ test cases | Each regex pattern matches expected commands; no false matches; None for complex commands |
| `grammar.py` | 5 tests | Dynamic grammar generation from mock PluginRegistry; valid GBNF syntax |
| `VoiceActivityDetector` | 5 tests | Silero engine loads; energy fallback works; `feed()` returns correct bool; `reset()` clears state |
| `TTSQueue` | 5 tests | Queue ordering; speak_and_wait blocks correctly; stop() flushes queue |
| `PiperTTS` | 3 tests | Binary detection; subprocess launch; fallback to pyttsx3 |

### Integration Tests

| Scenario | What's Verified |
|----------|----------------|
| Full pipeline: WAV → STT → fast-path → action | Simple command resolves without LLM |
| Full pipeline: WAV → STT → LLM+GBNF → action | Complex command produces valid JSON intent |
| Pipeline with Silero VAD | End-of-speech detected within 700ms after speech ends |
| TTS precache | Precached phrases play in < 50ms |
| Config backwards compat | Old config.toml (without new fields) loads without error |

### Latency Tests (benchmark suite)

See Section 10.

---

## 15. Implementation Order and Dependencies

```
Phase 0 (Baseline measurement) ───────────────────────> [MUST run first]
    ↓
Phase A (Always-warm) ────────────────────────────────> [Independent]
Phase B (Silero VAD + blocksize) ─────────────────────> [Independent]
Phase C (Piper TTS + TTSQueue) ───────────────────────> [Independent]
Phase D (Fast-path + smaller LLM + GBNF) ────────────> [Independent]
    ↓ (all complete)
Phase E (Streaming LLM→TTS) ──────────────────────────> [Depends on C + D]
    ↓
Phase Z (Validation against baseline) ────────────────> [Depends on all]
```

**Phases A, B, C, D are fully independent and can be implemented in parallel.**

---

## 16. Demo Script Refactoring

`demo_wakeword.py` currently has its own imperative pipeline loop (lines 130-317) separate from `Orchestrator`. This spec does NOT merge them (that's a separate refactor). Instead, `demo_wakeword.py` is updated to:

1. **Import `VoiceActivityDetector`** instead of `SilenceDetector` (alias makes this a no-op if kept)
2. **Use `try_fast_path()`** before LLM call
3. **Use new config defaults** (blocksize from config, VAD from config)
4. **Replace `SilenceDetector(silence_duration_ms=1500)` with `VoiceActivityDetector(config.vad)`**
5. **Replace `speak_and_wait()` calls** — these continue to work via module-level wrapper

---

## 17. Summary

This spec transforms Herald from a 3-5 second response time MVP into a **sub-2-second voice assistant** on CPU alone, with simple commands resolving in **< 1.3 seconds**.

**Key changes from v1/v2 (incorporating expert review feedback):**
1. **Regex fast-path** eliminates LLM entirely for ~60% of commands (< 10ms)
2. **Smaller LLM** (Qwen2.5-1.5B vs Phi-3 3.8B) achieves ~50 tok/s on CPU (realistic targets)
3. **Mandatory baseline measurement** before optimization (Phase 0)
4. **Dynamic GBNF grammar** generated from PluginRegistry (not static)
5. **`_parse_json` retained** as fallback (not eliminated)
6. **Multilingual `small` model** (not `small.en`) preserves Spanish support
7. **Complete VadConfig and TtsConfig** with all parameters exposed
8. **TTSQueue** for thread-safe sequential playback
9. **Lock-free deque** for audio capture at higher callback frequency
10. **Windows-specific handling** for Piper subprocess, WASAPI blocksize, config compat
11. **Test plan** covering units, integration, and latency benchmarks
12. **Proper dependency management** with correct package names and compatibility notes

**Total RAM: ~1.6GB** (down from v1's ~2.9GB thanks to smaller LLM).

**Review scores:**
- v1: Performance Engineer 74/100, Systems Architect 78/100
- v2: Performance Engineer 92/100, Systems Architect 93/100
- v3 (this version): Incorporates all remaining fixes from v2 review feedback
