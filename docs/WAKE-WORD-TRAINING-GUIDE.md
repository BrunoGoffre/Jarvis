# OpenWakeWord Custom Wake Word Training - Comprehensive Technical Guide

> Research compiled: 2026-04-04
> Purpose: Guide for training a custom "Hey Biwen" wake word and exploring command phrase recognition

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Custom Training Pipeline](#2-custom-training-pipeline)
3. [Training Data Generation (Synthetic TTS)](#3-training-data-generation-synthetic-tts)
4. [Negative Dataset Requirements](#4-negative-dataset-requirements)
5. [Training Process Details](#5-training-process-details)
6. [Fine-Tuning and Threshold Tuning](#6-fine-tuning-and-threshold-tuning)
7. [Beyond Wake Words - Command Phrase Recognition](#7-beyond-wake-words---command-phrase-recognition)
8. [Alternative Approaches](#8-alternative-approaches)
9. [Practical Recommendations for "Hey Biwen"](#9-practical-recommendations-for-hey-biwen)

---

## 1. Architecture Overview

OpenWakeWord uses a **three-stage inference pipeline**, each stage being a separate ONNX model:

```
Raw 16kHz PCM Audio
       |
       v
[1. Melspectrogram Model]  -- Converts raw audio to frequency spectrograms
       |
       v
[2. Embedding Model]      -- Google's pre-trained speech embedding CNN (frozen)
       |                      Input: (76, 32, 1) melspectrogram
       |                      Output: (1, 1, 1, 96) embedding vector
       |                      ~85% of total inference time
       v
[3. Classification Head]  -- Tiny DNN or 2-layer RNN trained per wake word
       |                      Input: 16 frames x 96 features = (16, 96)
       |                      Output: score 0.0 - 1.0
       v
Wake Word Detected? (score > threshold)
```

**Key design insight**: The embedding model is a frozen convolutional neural network derived from Google's speech embedding model (Apache-2.0 licensed from TFHub). It was pre-trained on massive amounts of audio data and is never retrained. Only the tiny classification head (~200 KB ONNX) is trained per wake word. This is why training works with 100% synthetic data -- the embedding model already understands speech acoustics.

**Performance characteristics**:
- Processes 16-bit, 16kHz PCM audio in 80ms frames
- Each embedding frame represents 1.28 seconds of audio (16 temporal steps x 80ms)
- Can run 15-20 models simultaneously on a Raspberry Pi 3 single core
- Final models are tiny: ~14 KB model graph + ~200 KB weights

---

## 2. Custom Training Pipeline

There are **four approaches** to training, from easiest to most flexible:

### Approach A: Google Colab Notebook (Fastest, Limited Control)

The official automated notebook can produce a model in under 1 hour with zero dev experience.

- **Notebook**: `notebooks/automatic_model_training.ipynb`
- **Colab link**: https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb
- **Caveat**: Colab notebooks frequently break due to dependency version drift (PyTorch 1.13.1, TensorFlow 2.8.1, and other 2022-era pinned versions). Many users report compatibility issues.

### Approach B: lgpearson1771/openwakeword-trainer (Recommended for Local Training)

A **13-step granular pipeline** that runs locally on WSL2/Linux with CUDA. Includes compatibility patches for modern library versions.

**Repository**: https://github.com/lgpearson1771/openwakeword-trainer

**System requirements**:
- WSL2 or native Linux (Ubuntu recommended)
- NVIDIA GPU with CUDA drivers (`nvidia-smi` must work)
- ~15 GB free disk space (deletable after training)
- Python 3.10+
- Training time: 1-2 hours (GPU) or 12-24 hours (CPU-only)

**The 13 steps**:

| Step | Name | Purpose | Duration |
|------|------|---------|----------|
| 1 | `check-env` | Validate Python, CUDA, critical imports | Instant |
| 2 | `apply-patches` | Fix torchaudio 2.10+/speechbrain/piper compat | Instant |
| 3 | `download` | Fetch datasets, Piper TTS model, tools | ~30 min |
| 4 | `verify-data` | Confirm file presence and sizes | Instant |
| 5 | `resolve-config` | Convert config paths to absolute references | Instant |
| 6 | `generate` | Synthesize clips using Piper TTS | ~10 min (GPU) |
| 7 | `resample-clips` | Sample-check audio sample rates | Instant |
| 8 | `verify-clips` | Validate clip counts and directories | Instant |
| 9 | `augment` | Add noise/music, extract mel features | ~30 min |
| 10 | `verify-features` | Inspect .npy feature arrays and dimensions | Instant |
| 11 | `train` | Train DNN classifier, export ONNX | ~30 min (GPU) |
| 12 | `verify-model` | Load-test via ONNX Runtime | Instant |
| 13 | `export` | Copy final model to `export/` directory | Instant |

**Configuration (YAML)**:
```yaml
model_name: "hey_biwen"
target_phrase:
  - "hey biwen"
custom_negative_phrases:
  - "hey between"
  - "hey bigwin"
  - "hey be when"
  - "biwen"
n_samples: 50000              # Positive training clips to synthesize
tts_batch_size: 25            # Lower if VRAM limited
model_type: "dnn"             # "dnn" (fast) or "rnn" (more capacity)
layer_size: 32                # Hidden units: 32=speed, 64/128=capacity
steps: 50000                  # Training iterations
target_false_positives_per_hour: 0.2
```

**Commands**:
```bash
# Full pipeline
python train_wakeword.py --config configs/hey_biwen.yaml

# Resume from a failed step
python train_wakeword.py --from augment

# Run a single step
python train_wakeword.py --step verify-clips

# Check state without running anything
python train_wakeword.py --verify-only

# List all steps
python train_wakeword.py --list-steps
```

**Output**: `export/hey_biwen.onnx` + `export/hey_biwen.onnx.data` (keep both files together)

### Approach C: CoreWorxLab/openwakeword-training (Docker + Kokoro TTS)

Uses Docker Compose with Kokoro TTS (67 synthetic voices) plus real voice recordings.

**Repository**: https://github.com/CoreWorxLab/openwakeword-training

**Key characteristics**:
- Generates ~13,000 positive samples using 67 Kokoro voices with speed variation (0.7x-1.3x)
- Real voice recordings weighted 3x compared to synthetic
- Docker handles all dependency issues
- Training: 4-8 hours depending on GPU (RTX 3060 12GB minimum)
- Output: ~400 KB `.onnx` file

**Usage**:
```bash
# Record your own samples (20-50 recordings recommended)
python record_samples.py

# Train with Docker
docker compose up

# CLI options
--wake-word "hey biwen"
--samples-per-voice 200
--training-steps 50000
--layer-size 64
```

**Important insight from CoreWorxLab**: Avoid phonetically similar negatives like "hey bee-when" as they actually degrade performance. Use only **clearly different phrases** as negatives.

### Approach D: Official Manual Notebook (Most Control)

The `notebooks/training_models.ipynb` gives full control over each step.

**Steps**:
1. Download/generate ~3,400 synthetic positive examples
2. Filter clips to 1.0-2.0 seconds duration
3. Mix with background audio at SNR 5-15 dB
4. Align phrase endings to within 0-200ms of window end (latency optimization)
5. Download negative data (FMA music, FSD50k noise, Common Voice speech)
6. Compute audio embeddings using frozen feature extraction model
7. Store features as memory-mapped NumPy arrays
8. Train fully-connected network in PyTorch
9. Export to ONNX

---

## 3. Training Data Generation (Synthetic TTS)

### TTS Engines That Work

| Engine | Pros | Cons |
|--------|------|------|
| **Piper TTS** | Official choice, many voices, runs locally, fast on GPU | Linux-only, older API can break |
| **Kokoro TTS** | 67 voices, speed variation, good diversity | Requires separate Docker container |
| **VITS** | Works on Ubuntu, no GPU needed for generation | Fewer voices available |
| **OpenAI TTS** | High quality, natural sounding | API cost, requires internet |
| **ElevenLabs** | Very natural, many accents | API cost, rate limits |
| **WaveGlow** | Open source | Known to produce silent audio on Windows |

### How Many Samples?

| Source | Quantity | Purpose |
|--------|----------|---------|
| Synthetic positive clips | 3,000 - 50,000 | Primary training data |
| Real voice recordings | 20 - 100 | Critical for real-world accuracy |
| Adversarial negative clips | 500 - 5,000 | Phonetically similar words to reject |

**Practical minimum**: ~3,100 total (3,000 synthetic + 100 real recordings). Users report tensor size mismatch errors below this threshold.

**Recommended for good quality**: 13,000+ synthetic with 50+ real recordings.

### Synthetic Data Augmentation

The pipeline applies these augmentations to make synthetic data sound realistic:

1. **Room Impulse Responses (RIR)**: Simulates different room acoustics (MIT environmental impulse response dataset)
2. **Background noise mixing**: Mixed at SNR 5-15 dB using AudioSet and FMA datasets
3. **Speed variation**: 0.7x to 1.3x playback speed
4. **Reverb**: Simulates echo and room characteristics
5. **Multiple voices**: Different genders, accents, speaking styles

### Data Download Sources

```bash
# MIT Room Impulse Responses (for augmentation)
# Via Hugging Face datasets library:
rir_dataset = datasets.load_dataset(
    "davidscripka/MIT_environmental_impulse_responses",
    split="train", streaming=True
)

# AudioSet background noise
wget https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/bal_train09.tar

# Free Music Archive (music backgrounds)
fma_dataset = datasets.load_dataset(
    "rudraml/fma", name="small", split="train", streaming=True
)

# Pre-computed negative features (~2,000 hours from ACAV100M)
wget https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/openwakeword_features_ACAV100M_2000_hrs_16bit.npy

# Validation set for false-positive rate estimation (~11 hours)
wget https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/main/validation_set_features.npy
```

---

## 4. Negative Dataset Requirements

### What Negative Data Is

Negative data is audio that does NOT contain the wake word. The model needs massive amounts of this to learn a low false-accept rate.

### Official Training Data Breakdown

The included pre-trained models use approximately **30,000 hours** of negative data:

| Dataset | Hours | Content |
|---------|-------|---------|
| ACAV100M | ~10,000 | Diverse multilingual speech, noise, music from real-world videos |
| Common Voice 11 | ~10,000 | Speech in various languages |
| Podcasts | ~10,000 | Conversational speech |
| Free Music Archive | ~1,000 | Music (instrumental and vocal) |

### Pre-Computed Features (Shortcut)

You do NOT need to download 30,000 hours of raw audio. OpenWakeWord provides pre-computed embedding features:

- **Training set**: `openwakeword_features_ACAV100M_2000_hrs_16bit.npy`
  - Shape: `(5,625,000, 16, 96)` -- approximately 2,000 hours
  - Each row: 16 temporal steps x 96 features = 1.28 seconds
  - These are already processed through the melspectrogram + embedding pipeline

- **Validation set**: `validation_set_features.npy`
  - ~11 hours of hand-selected audio for false-positive rate estimation
  - Broadly representative of different deployment environments

Both available at: https://huggingface.co/datasets/davidscripka/openwakeword_features

### Adversarial Negative Examples

Beyond general negative data, generate synthetic clips of **phonetically similar** words:

For "Hey Biwen", good adversarial negatives:
```yaml
custom_negative_phrases:
  - "hey between"
  - "hey bigwin"  
  - "hey be when"
  - "biwen"
  - "hey be one"
  - "hey bowen"
```

**However** (from CoreWorxLab's findings): Do NOT use extremely close phonetic matches. Negatives should be "clearly different phrases" -- overly similar negatives confuse the model rather than helping it discriminate.

---

## 5. Training Process Details

### Model Architecture

**Classification head (what you train)**:
```
Input: flattened audio features (16 x 96 = 1,536 dimensions)
       |
       v
Linear(1536, 32) --> LayerNorm --> ReLU
       |
       v
Linear(32, 32)   --> LayerNorm --> ReLU
       |
       v
Linear(32, 1)    --> Sigmoid
       |
       v
Output: score 0.0 to 1.0
```

Alternative: 2-layer RNN for better temporal modeling (set `model_type: "rnn"` in config).

### Training Hyperparameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| Batch size | 512 | |
| Epochs | 10 (manual) or 50,000 steps (auto) | |
| Optimizer | Adam | Learning rate 0.001 |
| Loss function | Binary cross-entropy | |
| Negative class weight | 10x | Reduces false positives |
| Learning rate schedule | Cosine decay with cycles | |
| Early stopping | Yes, with checkpoint averaging | |

### Training Techniques

1. **Checkpoint averaging**: Similar to stochastic weight averaging; preserves best validation performance
2. **Adaptive batch construction**: Focuses on high-loss examples as training converges
3. **Gradient accumulation**: Maintains stable large effective batch sizes
4. **Cyclic negative weight schedules**: Balances false-positive reduction throughout training

### Training Time Estimates

| Setup | Duration |
|-------|----------|
| Google Colab T4 GPU | ~1 hour |
| Local NVIDIA GPU (RTX 3060+) | 1-2 hours |
| CPU-only | 12-24 hours |
| CoreWorxLab Docker pipeline | 4-8 hours |

### Output Formats

The training script automatically generates:
- `model_name.onnx` -- ONNX format (primary, recommended)
- `model_name.tflite` -- TensorFlow Lite format (alternative)

Both work with the openWakeWord inference framework.

### Required Dependencies

```bash
pip install piper-phonemize webrtcvad
pip install torch torchinfo torchmetrics speechbrain
pip install audiomentations torch-audiomentations acoustics
pip install tensorflow-cpu tensorflow_probability onnx_tf
pip install pronouncing datasets deep-phonemizer
```

**Critical note**: Automated model training is **only supported on Linux** due to Piper TTS requirements. Windows users must use WSL2.

**Python version**: Use Python 3.10 specifically. Newer versions may have dependency conflicts.

---

## 6. Fine-Tuning and Threshold Tuning

### Detection Threshold

The default threshold is **0.5**. Adjust per deployment:

| Problem | Action | New Threshold |
|---------|--------|---------------|
| Too many false positives | Increase threshold | 0.6 -> 0.7 -> 0.8 |
| Missing real activations | Decrease threshold | 0.4 -> 0.3 |
| Similar-word confusion | Add confusing phrases to negatives and retrain | -- |

### Voice Activity Detection (VAD)

Enable Silero VAD to filter non-speech noise:

```python
from openwakeword.model import Model

model = Model(
    wakeword_models=["hey_biwen.onnx"],
    vad_threshold=0.5  # Only detect when VAD confirms speech is present
)
```

This significantly reduces false positives from environmental noise (TV, music, appliances).

### Custom Verifier Models (Speaker-Specific Filtering)

A **verifier model** is a second-stage logistic regression classifier that filters activations by speaker identity. Very effective at reducing false activations.

**Training a verifier**:

```python
import openwakeword

openwakeword.train_custom_verifier(
    positive_reference_clips=["clip1.wav", "clip2.wav", "clip3.wav"],
    negative_reference_clips=["noise1.wav", "other_speaker1.wav"],
    output_path="hey_biwen_verifier.pkl",
    model_name="hey_biwen.onnx"
)
```

**Using a verifier**:

```python
oww = openwakeword.Model(
    wakeword_models=["hey_biwen.onnx"],
    custom_verifier_models={"hey_biwen": "hey_biwen_verifier.pkl"},
    custom_verifier_threshold=0.3
)
```

**Data requirements for verifier**:
- Minimum **3 positive clips** per target speaker (the wake word said naturally)
- ~10 seconds of negative speech per speaker (talking without the wake word)
- Optionally: 5-second clips of ambient deployment audio or previous false activation recordings -- described as "one of the most effective ways to reduce false activations"
- Less than 5 minutes of recording per person

**When verifiers work best**:
- Fixed set of known users (family, team)
- Consistent acoustic environment
- Different environments need separate verifier models

### Speex Noise Suppression

Available on Linux for additional noise filtering:

```python
model = Model(
    wakeword_models=["hey_biwen.onnx"],
    enable_speex_noise_suppression=True
)
```

---

## 7. Beyond Wake Words - Command Phrase Recognition

### Can OpenWakeWord Detect Command Phrases?

**Yes.** OpenWakeWord is explicitly described as a "wake word (or phrase) detection framework." The included pre-trained models demonstrate this:

| Model | Type |
|-------|------|
| "alexa" | Single wake word |
| "hey jarvis" | Wake phrase |
| "current weather" | Command phrase |
| "timers" | Command keyword |

The author states openWakeWord is "a viable approach for the task of spoken language understanding (SLU)" and that "models are able to handle some variability in the phrasing of a given command."

### Architecture for Multiple Commands

To recognize distinct commands ("play music", "next song", "stop", "volume up"), there are two approaches:

**Approach 1: One Model Per Command**

Train a separate small model for each command phrase. Since models are ~200 KB each and 15-20 can run simultaneously on a Raspberry Pi, this is practical for up to ~15 commands.

```python
model = Model(wakeword_models=[
    "hey_biwen.onnx",     # Wake word
    "play_music.onnx",    # Command
    "next_song.onnx",     # Command
    "stop_playing.onnx",  # Command
    "volume_up.onnx",     # Command
])

# Check which activated
for name, score in prediction.items():
    if score > 0.5:
        handle_command(name)
```

**Approach 2: Multi-Class Classification Head**

Instead of binary (wake word vs not), train one model with multiple output classes. This requires modifying the training pipeline but shares computation.

### Limitations of Phrase Detection

- Works best with **fixed phrases**, not free-form speech
- Handles some variation in speed and pronunciation but not full paraphrasing
- "Play some music" and "play music" might both work, but "put on some tunes" would not
- Two-word phrases work better than single words (more acoustic signal)
- Best for a small vocabulary of 5-20 distinct commands

---

## 8. Alternative Approaches

### Option A: Wake Word + Local LLM for Command Interpretation

**Architecture**:
```
[OpenWakeWord]  -->  wake word detected?
       |                    |
       | no                 | yes
       v                    v
    (idle)          [Whisper STT] --> transcribe speech
                           |
                           v
                    [Local LLM] --> interpret intent
                           |
                           v
                    Execute command
```

**How it works**:
1. OpenWakeWord runs continuously, detecting "Hey Biwen" (very low CPU)
2. On detection, activate Whisper STT to transcribe the following speech
3. Feed transcript to a local LLM (via Ollama/llama.cpp) for intent classification
4. LLM interprets the command and returns structured action

**Advantages**:
- Handles infinite command variations ("play music", "put on some tunes", "I want to hear songs")
- No per-command model training needed
- LLM can handle context, disambiguation, follow-up questions
- With a 12 GB GPU: Whisper turbo INT8 + 8B chat model + Piper TTS runs with ~1 second latency

**Disadvantages**:
- Higher latency than direct phrase detection (~1s vs ~100ms)
- Requires GPU for acceptable speed
- More complex pipeline
- Higher power consumption (not suitable for always-on battery devices)

**Practical stack**:
```
Wake word:  OpenWakeWord (always-on, low CPU)
STT:        Whisper (faster-whisper or whisper.cpp)
LLM:        Ollama with Llama 3 8B or Phi-3
TTS:        Piper TTS
```

### Option B: Google Speech Commands Dataset

**Dataset**: https://huggingface.co/datasets/google/speech_commands

- 105,829 labeled utterances
- 16kHz, 16-bit, ~1 second each
- 35 words: yes, no, up, down, left, right, on, off, stop, go, etc.
- Standard 12-class benchmark task

**Use case**: If your commands map to a small fixed vocabulary (stop, go, yes, no, up, down), you can train a keyword spotting model directly on this dataset using TensorFlow Lite.

**Limitations**: Fixed vocabulary only. Cannot handle "play music" or custom phrases without retraining with custom data.

### Option C: Hybrid Approach (Recommended)

Combine OpenWakeWord for wake word + a few critical commands, with LLM fallback for everything else:

```
Always running (low CPU):
  - OpenWakeWord: "hey biwen" (wake), "stop" (emergency), "cancel"

After wake word detected (GPU active):
  - Whisper STT -> Local LLM -> intent classification -> action
  - Timeout after 10 seconds of silence -> return to idle
```

This gives you instant response for critical commands and natural language understanding for complex requests, while keeping power consumption low during idle.

### Comparison Table

| Approach | Latency | Flexibility | CPU/GPU | Training Effort |
|----------|---------|-------------|---------|-----------------|
| OpenWakeWord per-command models | ~100ms | Fixed phrases only | CPU only | Medium (per phrase) |
| Wake + Whisper + LLM | ~1-2s | Infinite variations | GPU needed | Low (one-time setup) |
| Google Speech Commands | ~100ms | 35 fixed words | CPU only | Low (pre-trained) |
| Hybrid (recommended) | 100ms-2s | Best of both | CPU idle, GPU on demand | Medium |

---

## 9. Practical Recommendations for "Hey Biwen"

### Fastest Path to a Working Model

**Step 1: Use lgpearson1771/openwakeword-trainer** (1-2 hours total)

```bash
# In WSL2
git clone https://github.com/lgpearson1771/openwakeword-trainer.git
cd openwakeword-trainer

python3 -m venv ~/.oww-trainer-venv
source ~/.oww-trainer-venv/bin/activate
pip install -r requirements.txt

# Create config
cat > configs/hey_biwen.yaml << 'EOF'
model_name: "hey_biwen"
target_phrase:
  - "hey biwen"
custom_negative_phrases:
  - "hey between"
  - "biwen"
  - "hey be one"
  - "hey bowen"
n_samples: 50000
model_type: "dnn"
layer_size: 32
steps: 50000
target_false_positives_per_hour: 0.2
EOF

# Run full pipeline
python train_wakeword.py --config configs/hey_biwen.yaml

# Output: export/hey_biwen.onnx + export/hey_biwen.onnx.data
```

**Step 2: Record real samples for verifier** (5 minutes)

Record 20-50 clips of yourself saying "Hey Biwen" with varied tone, speed, and distance from mic. Each clip ~2 seconds.

**Step 3: Train verifier for your voice**

```python
import openwakeword

openwakeword.train_custom_verifier(
    positive_reference_clips=["clip01.wav", "clip02.wav", ...],  # Your recordings
    negative_reference_clips=["background.wav", "other_speech.wav"],
    output_path="hey_biwen_verifier.pkl",
    model_name="hey_biwen.onnx"
)
```

**Step 4: Test**

```python
from openwakeword.model import Model

model = Model(
    wakeword_models=["export/hey_biwen.onnx"],
    custom_verifier_models={"hey_biwen": "hey_biwen_verifier.pkl"},
    custom_verifier_threshold=0.3,
    vad_threshold=0.5
)

# Feed 16kHz audio frames and check predictions
prediction = model.predict(audio_frame)
```

### What's Realistic for a Solo Developer

| Task | Time Estimate | Difficulty |
|------|---------------|------------|
| Set up training environment (WSL2 + CUDA) | 1-2 hours | Low |
| Train initial "Hey Biwen" model | 1-2 hours | Low |
| Record real voice samples + verifier | 30 min | Low |
| Threshold tuning and testing | 1-2 hours | Medium |
| Integration into application | 2-4 hours | Medium |
| Train additional command models (5 commands) | 5-10 hours | Medium |
| Set up Whisper + LLM pipeline for free-form | 4-8 hours | Medium |
| **Total for wake word only** | **~1 day** | |
| **Total for wake word + command system** | **~3-5 days** | |

### Potential Issues with "Hey Biwen"

1. **Unusual word**: "Biwen" is not a common English word, which is actually an **advantage** -- fewer false positives from everyday speech
2. **Two-word phrase**: "Hey Biwen" follows the recommended pattern (prefix + unique word) for strong acoustic signature
3. **TTS pronunciation**: Synthetic TTS may mispronounce "Biwen". If so, add phonetic spelling variants to `target_phrase`:
   ```yaml
   target_phrase:
     - "hey biwen"
     - "hey bee wen"
     - "hey biwhen"
   ```
4. **Real recordings critical**: Because "Biwen" is unusual, TTS voices may not pronounce it naturally. Recording 50+ real samples and weighting them higher will significantly improve accuracy.

### Audio Input Requirements

- **Format**: 16-bit PCM
- **Sample rate**: 16,000 Hz (16kHz)
- **Frame size**: 1,280 samples per frame (80ms)
- **Chunk alignment**: Send in 1,280-sample chunks (or multiples). Performance degrades with misaligned chunks.

---

## Appendix A: Key Resources

| Resource | URL |
|----------|-----|
| OpenWakeWord GitHub | https://github.com/dscripka/openWakeWord |
| Official Training Notebook (auto) | https://github.com/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb |
| Official Training Notebook (manual) | https://github.com/dscripka/openWakeWord/blob/main/notebooks/training_models.ipynb |
| Colab Notebook | https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb |
| Custom Verifier Docs | https://github.com/dscripka/openWakeWord/blob/main/docs/custom_verifier_models.md |
| Pre-computed Features (HuggingFace) | https://huggingface.co/datasets/davidscripka/openwakeword_features |
| openwakeword-trainer (13-step) | https://github.com/lgpearson1771/openwakeword-trainer |
| CoreWorxLab Training (Docker+Kokoro) | https://github.com/CoreWorxLab/openwakeword-training |
| Community Discussion #45 | https://github.com/dscripka/openWakeWord/discussions/45 |
| Google Speech Commands Dataset | https://huggingface.co/datasets/google/speech_commands |
| Home Assistant Wake Word Guide | https://www.home-assistant.io/voice_control/create_wake_word/ |
| openwakeword.com | https://openwakeword.com/ |

## Appendix B: Dependency Versions (Known Working)

The official training pipeline pins these versions (2022-era):

```
PyTorch==1.13.1
TensorFlow==2.8.1
speechbrain (compatible with above)
torchaudio (compatible with PyTorch version)
piper-phonemize
webrtcvad
```

The lgpearson1771 trainer patches compatibility for modern versions:
- torchaudio 2.10+ (removed `load()`/`info()` APIs)
- setuptools >= 82 (deprecated `pkg_resources`)
- Piper v2+ (changed `model=` keyword argument)

## Appendix C: YAML Config Reference (lgpearson1771 trainer)

```yaml
# Required
model_name: "hey_biwen"          # Output filename identifier
target_phrase:                    # Phrases to detect (list)
  - "hey biwen"

# Recommended
custom_negative_phrases:          # Phrases to reject (reduces false positives)
  - "hey between"
  - "biwen"

# Training parameters
n_samples: 50000                  # Positive training clips to synthesize
tts_batch_size: 25                # Lower for limited VRAM (e.g., 10)
model_type: "dnn"                 # "dnn" (fast, default) or "rnn" (more capacity)
layer_size: 32                    # Hidden units: 32=speed, 64/128=more capacity
steps: 50000                      # Training iterations
target_false_positives_per_hour: 0.2  # Desired false-alarm rate
```

## Appendix D: Official Auto-Training Config Reference

```yaml
target_phrase: ["hey biwen"]
model_name: "hey_biwen"
n_samples: 1000                   # Positive/negative training examples
n_samples_val: 1000               # Validation examples for early stopping
steps: 10000                      # Training iterations
target_accuracy: 0.6              # Minimum accuracy threshold
target_recall: 0.25               # Minimum recall requirement
background_paths:                 # Noise/background audio directories
  - './audioset_16k'
  - './fma'
false_positive_validation_data_path: "validation_set_features.npy"
feature_data_files:               # Pre-computed embeddings
  ACAV100M_sample: "features.npy"
```
