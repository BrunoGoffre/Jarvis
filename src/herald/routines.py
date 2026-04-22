"""Routine system — trigger sequences of actions with a single voice command.

Supports parallel execution: steps with the same `group` number run simultaneously.
Steps with different groups run sequentially. group=0 (default) runs alone.
"""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field

import structlog

from herald.actions.executor import ActionExecutor
from herald.feedback.tts import speak_and_wait
from herald.intent.parser import ParsedIntent

logger = structlog.get_logger()


@dataclass
class RoutineStep:
    """A single step in a routine."""
    action: str
    params: dict[str, object] = field(default_factory=dict)
    delay_after_s: float = 0.0
    speak: str = ""
    group: int = 0  # Steps with same group run in parallel. 0 = sequential


@dataclass
class Routine:
    """A named sequence of actions triggered by a phrase."""
    name: str
    trigger_phrases: list[str]
    steps: list[RoutineStep]
    greeting: str = ""


class RoutineManager:
    """Manages and executes routines."""

    def __init__(self, executor: ActionExecutor) -> None:
        self._routines: dict[str, Routine] = {}
        self._executor = executor

    def register(self, routine: Routine) -> None:
        self._routines[routine.name] = routine
        logger.info("routine.registered", name=routine.name,
                     triggers=routine.trigger_phrases)

    def find_matching(self, transcript: str) -> Routine | None:
        """Match transcript to routine. Longest trigger matches first."""
        transcript_lower = transcript.lower().strip()

        all_triggers: list[tuple[str, Routine]] = []
        for routine in self._routines.values():
            for trigger in routine.trigger_phrases:
                all_triggers.append((trigger.lower(), routine))

        all_triggers.sort(key=lambda x: len(x[0]), reverse=True)

        for trigger, routine in all_triggers:
            if trigger in transcript_lower:
                return routine
        return None

    async def execute(self, routine: Routine) -> None:
        """Execute routine steps. Steps with same group run in parallel."""
        logger.info("routine.starting", name=routine.name, steps=len(routine.steps))
        print(f"\n  [ROUTINE] Starting '{routine.name}'")

        if routine.greeting:
            speak_and_wait(routine.greeting)

        # Group steps by group number. group=0 means "run alone sequentially"
        # Assign auto-incrementing group to group=0 steps so each runs alone
        grouped: dict[int, list[RoutineStep]] = {}
        auto_group = 1000
        for step in routine.steps:
            if step.group == 0:
                grouped[auto_group] = [step]
                auto_group += 1
            else:
                if step.group not in grouped:
                    grouped[step.group] = []
                grouped[step.group].append(step)

        # Execute groups in order
        for group_id in sorted(grouped.keys()):
            group_steps = grouped[group_id]

            if len(group_steps) == 1:
                # Single step — run directly
                await self._run_step(group_steps[0])
            else:
                # Parallel steps — run in threads
                print(f"  [ROUTINE] Running {len(group_steps)} steps in parallel...")
                threads: list[threading.Thread] = []
                for step in group_steps:
                    t = threading.Thread(
                        target=self._run_step_sync, args=(step,), daemon=True
                    )
                    threads.append(t)
                    t.start()

                for t in threads:
                    t.join(timeout=30)

    async def _run_step(self, step: RoutineStep) -> None:
        """Execute a single step."""
        print(f"  [ROUTINE] {step.action} {step.params}")

        intent = ParsedIntent(action=step.action, params=step.params)
        result = await self._executor.execute(intent)

        if result.success:
            print(f"  [ROUTINE] + {result.message}")
            if result.data and result.data.get("spoken"):
                speak_and_wait(result.message)
        else:
            print(f"  [ROUTINE] x {result.message}")

        if step.speak:
            speak_and_wait(step.speak)

        if step.delay_after_s > 0:
            await asyncio.sleep(step.delay_after_s)

    def _run_step_sync(self, step: RoutineStep) -> None:
        """Synchronous wrapper for running a step in a thread."""
        import asyncio as _aio
        loop = _aio.new_event_loop()
        try:
            loop.run_until_complete(self._run_step(step))
        finally:
            loop.close()

    def list_routines(self) -> list[str]:
        return list(self._routines.keys())

    def get_trigger_phrases(self) -> list[str]:
        phrases = []
        for routine in self._routines.values():
            phrases.extend(routine.trigger_phrases)
        return phrases
