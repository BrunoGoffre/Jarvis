"""Feedback manager — coordinates sounds and notifications."""

from __future__ import annotations

from herald.actions.plugin import ActionResult
from herald.feedback import sounds, toasts


class FeedbackManager:
    """Centralized feedback to the user via sounds and toasts."""

    def on_wake_word(self) -> None:
        """Wake word detected — play listening chime."""
        sounds.play_listening()

    def on_recording_start(self) -> None:
        """Recording started."""
        sounds.play_recording_start()

    def on_recording_end(self) -> None:
        """Recording ended (silence detected)."""
        sounds.play_recording_end()

    def on_thinking(self) -> None:
        """Models still loading — playing thinking tone."""
        sounds.play_thinking()

    def on_action_success(self, result: ActionResult) -> None:
        """Action completed successfully."""
        sounds.play_success()
        toasts.notify("Herald", result.message)

    def on_action_error(self, result: ActionResult) -> None:
        """Action failed."""
        sounds.play_error()
        toasts.notify("Herald - Error", result.message)

    def on_confirmation_needed(self, description: str) -> None:
        """Action requires confirmation."""
        sounds.play_confirm()
        toasts.notify("Herald - Confirm?", description)

    def on_blocked(self, reason: str) -> None:
        """Action was blocked."""
        sounds.play_error()
        toasts.notify("Herald - Blocked", reason)

    def on_unknown_command(self, transcript: str) -> None:
        """Could not understand the command."""
        sounds.play_error()
        toasts.notify("Herald", f"Didn't understand: {transcript}")
