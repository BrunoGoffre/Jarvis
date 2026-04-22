"""Permission Gate — The Commandments.

These rules are ABSOLUTE. They apply to ALL modes. They cannot be disabled,
bypassed, or overridden by config. They are hardcoded. No code path may
circumvent them.
"""

from __future__ import annotations

import re

import structlog

from herald.intent.parser import ParsedIntent

logger = structlog.get_logger()

# ─── The Commandments ──────────────────────────────────────────────────────
# Patterns that ALWAYS require confirmation before execution.
# These are regex patterns matched against the full command string.
DESTRUCTIVE_PATTERNS: list[re.Pattern[str]] = [
    # File/folder deletion
    re.compile(r'\b(del|delete|remove|rm|rmdir|rd)\b', re.IGNORECASE),
    re.compile(r'\bshutil\s*\.\s*rmtree\b', re.IGNORECASE),
    re.compile(r'\b(erase|wipe|purge|clean)\b', re.IGNORECASE),

    # OS configuration
    re.compile(r'\b(reg|regedit|registry)\b', re.IGNORECASE),
    re.compile(r'\b(netsh|firewall)\b', re.IGNORECASE),
    re.compile(r'\b(sc\s+(stop|delete|config)|net\s+stop)\b', re.IGNORECASE),
    re.compile(r'\b(bcdedit|msconfig)\b', re.IGNORECASE),

    # Credential/security modifications
    re.compile(r'\b(passwd|password|credential|secret|key|cert)\b.*\b(delete|remove|change|modify)\b', re.IGNORECASE),

    # Disk formatting
    re.compile(r'\b(format|diskpart)\b', re.IGNORECASE),

    # Uninstall programs
    re.compile(r'\b(uninstall|wmic\s+product)\b', re.IGNORECASE),

    # Kill critical processes
    re.compile(r'\b(taskkill|kill)\b.*\b(system|svchost|csrss|lsass|winlogon|explorer)\b', re.IGNORECASE),

    # Shutdown/restart
    re.compile(r'\b(shutdown|restart|reboot)\b', re.IGNORECASE),
]

# Shell injection patterns — always rejected, not just confirmed
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r'[;&|]'),           # command chaining
    re.compile(r'`'),               # backtick execution
    re.compile(r'\$\('),            # subshell
    re.compile(r'>\s*>'),           # append redirect (>> could overwrite logs)
]


class PermissionGate:
    """Enforces the Commandments — destructive actions require confirmation."""

    def __init__(self, extra_confirm_actions: list[str] | None = None) -> None:
        # Actions added via config (on top of commandments)
        self._extra_confirm = set(extra_confirm_actions or [])

    def check(self, intent: ParsedIntent) -> PermissionResult:
        """Check if an intent requires confirmation or should be rejected.

        Returns:
            PermissionResult with the decision
        """
        # Step 1: Check for shell injection in ALL string params
        for value in intent.params.values():
            if isinstance(value, str):
                for pattern in INJECTION_PATTERNS:
                    if pattern.search(value):
                        logger.warning(
                            "permission.injection_blocked",
                            action=intent.action,
                            param_value=value,
                        )
                        return PermissionResult(
                            allowed=False,
                            needs_confirmation=False,
                            reason=f"Blocked: suspicious pattern in parameter",
                        )

        # Step 2: Check if plugin itself requires confirmation
        needs_confirm = False

        # Step 3: Check commandments — destructive patterns in params
        for value in intent.params.values():
            if isinstance(value, str):
                for pattern in DESTRUCTIVE_PATTERNS:
                    if pattern.search(value):
                        needs_confirm = True
                        logger.info(
                            "permission.commandment_triggered",
                            action=intent.action,
                            pattern=pattern.pattern,
                        )
                        break
            if needs_confirm:
                break

        # Step 4: Check config-level extra confirmations
        if intent.action in self._extra_confirm:
            needs_confirm = True

        if needs_confirm:
            return PermissionResult(
                allowed=True,
                needs_confirmation=True,
                reason="Destructive action — requires confirmation",
            )

        # All clear — execute immediately
        return PermissionResult(allowed=True, needs_confirmation=False, reason="")


class PermissionResult:
    """Result of a permission check."""

    def __init__(self, allowed: bool, needs_confirmation: bool, reason: str) -> None:
        self.allowed = allowed
        self.needs_confirmation = needs_confirmation
        self.reason = reason

    def __repr__(self) -> str:
        return (
            f"PermissionResult(allowed={self.allowed}, "
            f"needs_confirmation={self.needs_confirmation}, "
            f"reason={self.reason!r})"
        )
