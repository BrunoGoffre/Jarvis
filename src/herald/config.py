"""Configuration management — TOML + Pydantic validation."""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


# ---------------------------------------------------------------------------
# Config models
# ---------------------------------------------------------------------------

# Default models directory — next to the project source
# Can be overridden per-model via model_path in config.toml
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"


class GeneralConfig(BaseModel):
    language: str = "en"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class ActivationMode(str, Enum):
    WAKE_WORD = "wake_word"
    PUSH_TO_TALK = "push_to_talk"
    BOTH = "both"


class ActivationConfig(BaseModel):
    mode: ActivationMode = ActivationMode.BOTH
    wake_word: str = "biwen"
    push_to_talk_key: str = "ctrl+shift+h"
    push_to_talk_mode: Literal["hold", "toggle"] = "hold"


class AudioConfig(BaseModel):
    input_device: str = "default"
    sample_rate: int = 16000
    blocksize: int = 512  # Audio chunk size in samples (was hardcoded 2048)
    silence_timeout_ms: int = 1500  # Deprecated when vad.engine="silero"


class VadConfig(BaseModel):
    """Voice Activity Detection configuration."""
    engine: Literal["silero", "energy"] = "silero"
    threshold: float = 0.25  # Speech probability threshold (Silero v5, lowered from 0.45)
    min_speech_duration_ms: int = 250  # Ignore noise bursts shorter than this
    min_silence_duration_ms: int = 700  # End-of-speech after this much silence
    speech_pad_ms: int = 30  # Pad speech boundaries


class SttConfig(BaseModel):
    model: str = "small"  # Multilingual (supports es + en). Use "small.en" for English-only
    model_path: str = ""  # auto-resolved to ~/.herald/models/whisper/
    gpu: bool = False  # CPU-first: no GPU by default
    n_threads: int = 4  # CPU threads for inference (half of typical 8-core Ryzen)

    def resolve_model_path(self) -> Path:
        """Resolve to absolute path. model_path overrides auto-resolution."""
        if self.model_path:
            return Path(self.model_path)
        return MODELS_DIR / "whisper" / f"ggml-{self.model}.bin"

    def validate_model_exists(self) -> bool:
        """Check that the model file exists before attempting to load."""
        return self.resolve_model_path().exists()


class LlmConfig(BaseModel):
    model: str = "qwen2.5-1.5b-instruct-q4_k_m"  # Smaller model for CPU speed
    model_path: str = ""  # auto-resolved to ~/.herald/models/llm/
    gpu: bool = False  # CPU-first: no GPU by default
    temperature: float = 0.1
    max_tokens: int = 100  # Reduced from 256 (intent JSON is 20-60 tokens)
    n_gpu_layers: int = 0  # CPU-first: no GPU layers by default
    n_ctx: int = 2048  # Reduced from 4096 (voice commands are short)
    n_threads: int = 4  # CPU threads (half of typical 8-core)
    use_grammar: bool = True  # Enable GBNF grammar-constrained generation
    use_fast_path: bool = True  # Enable regex fast-path (skip LLM for simple commands)
    stream_to_tts: bool = True  # Stream LLM output to TTS for answer_question

    def resolve_model_path(self) -> Path:
        """Resolve to absolute path. model_path overrides auto-resolution."""
        if self.model_path:
            return Path(self.model_path)
        return MODELS_DIR / "llm" / f"{self.model}.gguf"

    def validate_model_exists(self) -> bool:
        """Check that the model file exists before attempting to load."""
        return self.resolve_model_path().exists()


class ResourceConfig(BaseModel):
    preload_on_startup: bool = True  # Load all models at startup, never unload
    startup_timeout_s: int = 60  # Hard timeout for model loading at startup
    # Deprecated — kept for backwards compat, ignored when preload_on_startup=True:
    warm_timeout_s: int = 300
    model_load_timeout_s: int = 30


class FeedbackConfig(BaseModel):
    mode: Literal["sounds_and_toasts", "tts", "all", "silent"] = "sounds_and_toasts"
    notification_timeout_s: int = 5


class TtsConfig(BaseModel):
    """Text-to-Speech configuration."""
    engine: Literal["gemini", "piper", "pyttsx3", "none"] = "gemini"
    piper_model: str = ""  # Auto-resolved based on language
    piper_binary_path: str = ""  # Override for Piper executable location
    piper_speaker: int = 0
    rate: float = 1.0  # Speed multiplier
    precached_phrases: list[str] = Field(default_factory=lambda: [
        "Listo", "No entendi", "Cancelado", "Confirmado",
        "Bloqueado", "Hubo un error", "Un momento",
    ])


class ConfirmationConfig(BaseModel):
    timeout_s: int = 10
    confirm_words: list[str] = Field(
        default_factory=lambda: ["yes", "confirm", "do it", "go ahead"]
    )
    cancel_words: list[str] = Field(
        default_factory=lambda: ["no", "cancel", "stop", "nevermind"]
    )
    default_on_timeout: Literal["cancel"] = "cancel"  # Always cancel — commandment


class PermissionsConfig(BaseModel):
    # Additional actions that should require confirmation (beyond commandments)
    confirm: list[str] = Field(default_factory=list)
    confirmation: ConfirmationConfig = Field(default_factory=ConfirmationConfig)


class HeraldConfig(BaseModel):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    activation: ActivationConfig = Field(default_factory=ActivationConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    stt: SttConfig = Field(default_factory=SttConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    resources: ResourceConfig = Field(default_factory=ResourceConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    tts: TtsConfig = Field(default_factory=TtsConfig)
    permissions: PermissionsConfig = Field(default_factory=PermissionsConfig)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_DIR = Path.home() / ".herald"
DEFAULT_CONFIG_PATH = DEFAULT_CONFIG_DIR / "config.toml"


def load_config(path: Path | None = None) -> HeraldConfig:
    """Load config from TOML file, falling back to defaults."""
    config_path = path or DEFAULT_CONFIG_PATH

    if config_path.exists():
        with open(config_path, "rb") as f:
            data = tomllib.load(f)
        return HeraldConfig.model_validate(data)

    # No config file — use defaults and create the directory
    DEFAULT_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    return HeraldConfig()
