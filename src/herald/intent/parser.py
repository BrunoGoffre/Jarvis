"""LLM-based intent parser via llama-cpp-python — in-process, zero network access.

Supports GBNF grammar-constrained generation for guaranteed valid JSON output.
The _parse_json fallback is retained for streaming/free-form paths and edge cases.
"""

from __future__ import annotations

import json
import re
from typing import Generator

import structlog
from llama_cpp import Llama, LlamaGrammar

from herald.config import LlmConfig
from herald.intent.prompts import build_system_prompt, build_user_prompt

logger = structlog.get_logger()


class ParsedIntent:
    """Structured intent parsed from a voice command."""

    def __init__(self, action: str, params: dict[str, object]) -> None:
        self.action = action
        self.params = params

    def __repr__(self) -> str:
        return f"ParsedIntent(action={self.action!r}, params={self.params!r})"


class IntentParser:
    """Parses voice transcripts into structured intents using a local LLM."""

    def __init__(self, config: LlmConfig) -> None:
        self._config = config
        self._llm: Llama | None = None
        self._system_prompt: str = ""
        self._grammar: LlamaGrammar | None = None
        self._grammar_str: str = ""

    def load(self) -> None:
        """Load the LLM into memory. Called during startup or ACTIVATED state."""
        if self._llm is not None:
            return

        model_path = self._config.resolve_model_path()
        logger.info("llm.loading", path=str(model_path))

        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=self._config.n_ctx,
            n_gpu_layers=self._config.n_gpu_layers if self._config.gpu else 0,
            n_threads=self._config.n_threads,
            use_mmap=False,  # Deterministic latency — no page faults during inference
            verbose=False,
        )
        logger.info("llm.loaded")

    def unload(self) -> None:
        """Unload model to free memory."""
        if self._llm is not None:
            del self._llm
            self._llm = None
            self._grammar = None
            logger.info("llm.unloaded")

    def set_actions_schema(self, schema: str) -> None:
        """Set the available actions schema for the system prompt."""
        self._system_prompt = build_system_prompt(schema)

    def update_grammar(self, action_names: list[str]) -> None:
        """Rebuild the GBNF grammar from a list of action names.

        Called after plugin discovery so that new plugins get grammar support.
        """
        from herald.intent.grammar import build_grammar
        self._grammar_str = build_grammar(action_names)
        try:
            self._grammar = LlamaGrammar.from_string(self._grammar_str)
            logger.info("llm.grammar_loaded", actions=action_names)
        except Exception as e:
            logger.warning("llm.grammar_failed", error=str(e))
            self._grammar = None

    def parse(self, transcript: str) -> ParsedIntent:
        """Parse a voice transcript into a structured intent.

        Uses GBNF grammar if available and config.use_grammar is True.
        Falls back to free-form generation + _parse_json otherwise.
        """
        if self._llm is None:
            raise RuntimeError("LLM not loaded. Call load() first.")

        user_msg = build_user_prompt(transcript)

        # Defensive: truncate if prompt would exceed context window
        max_prompt_chars = (self._config.n_ctx - self._config.max_tokens) * 3
        total_chars = len(self._system_prompt) + len(user_msg)
        if total_chars > max_prompt_chars:
            allowed = max_prompt_chars - len(self._system_prompt)
            user_msg = user_msg[:max(allowed, 50)]
            logger.warning("llm.prompt_truncated", original=total_chars)

        # Build kwargs
        kwargs: dict = {
            "max_tokens": self._config.max_tokens,
            "temperature": self._config.temperature,
            "stop": ["\n\n", "User:", "user:", '"}\n'],
        }

        # Use GBNF grammar if available
        use_grammar = (
            self._config.use_grammar
            and self._grammar is not None
        )
        if use_grammar:
            kwargs["grammar"] = self._grammar

        # Try chat completion first, fall back to raw completion
        try:
            response = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                **kwargs,
            )
            raw_text = response["choices"][0]["message"]["content"]  # type: ignore[index]
        except Exception:
            # Fallback: raw completion
            prompt = f"{self._system_prompt}\n\n\"{transcript}\" ->"
            if "grammar" in kwargs:
                del kwargs["grammar"]  # Raw completion may not support grammar
            response = self._llm(
                prompt,
                max_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
                stop=["\n\n", "User:", "user:", "\n\""],
            )
            raw_text = response["choices"][0]["text"]  # type: ignore[index]

        logger.debug("llm.raw_response", text=raw_text)

        return self._parse_json(raw_text, transcript)

    def parse_streaming(self, transcript: str, prompt_override: str = "") -> Generator[str, None, None]:
        """Yield tokens as they're generated (no grammar — free-form).

        Used for answer_question streaming to TTS.
        """
        if self._llm is None:
            raise RuntimeError("LLM not loaded. Call load() first.")

        system = prompt_override or self._system_prompt
        user_msg = build_user_prompt(transcript)

        try:
            for chunk in self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
                stream=True,
            ):
                token = chunk["choices"][0]["delta"].get("content", "")  # type: ignore[index]
                if token:
                    yield token
        except Exception as e:
            logger.warning("llm.stream_error", error=str(e))

    def _parse_json(self, raw_text: str, original_transcript: str) -> ParsedIntent:
        """Extract JSON from LLM response, handling common formatting issues.

        Retained as safety net for: streaming path, grammar disabled, edge cases.
        """
        text = raw_text.strip()

        # Strip markdown code block wrappers
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        text = text.strip()

        # Find the outermost JSON object
        brace_start = text.find('{')
        if brace_start != -1:
            depth = 0
            for i in range(brace_start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        text = text[brace_start:i + 1]
                        break

        try:
            data = json.loads(text)
            if not isinstance(data, dict):
                return ParsedIntent(action="unknown", params={})
            action = str(data.get("action", "unknown"))
            params = data.get("params", {})
            if not isinstance(params, dict):
                params = {}
            intent = ParsedIntent(action=action, params=params)
            logger.info("llm.parsed", intent=repr(intent))
            return intent
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as e:
            logger.warning(
                "llm.parse_failed",
                error=str(e),
                raw=raw_text,
                transcript=original_transcript,
            )
            return ParsedIntent(action="unknown", params={})

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None
