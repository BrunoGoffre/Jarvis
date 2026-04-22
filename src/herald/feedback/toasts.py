"""Windows toast notifications for Herald feedback."""

from __future__ import annotations

import structlog

logger = structlog.get_logger()


def notify(title: str, message: str, timeout: int = 5) -> None:
    """Show a Windows toast notification."""
    try:
        from plyer import notification
        notification.notify(
            title=title,
            message=message,
            timeout=timeout,
            app_name="Herald",
        )
    except Exception as e:
        # Fallback: just log it
        logger.info("toast.fallback", title=title, message=message, error=str(e))
        print(f"[Herald] {title}: {message}")
