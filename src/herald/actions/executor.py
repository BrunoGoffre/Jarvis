"""Action executor — dispatches validated intents to plugins."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

import structlog

from herald.actions.plugin import Action, ActionResult
from herald.actions.registry import PluginRegistry
from herald.intent.parser import ParsedIntent

logger = structlog.get_logger()

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="action")


class ActionExecutor:
    """Executes actions by dispatching to registered plugins."""

    def __init__(self, registry: PluginRegistry) -> None:
        self._registry = registry

    async def execute(self, intent: ParsedIntent) -> ActionResult:
        """Execute an action from a parsed intent.

        Args:
            intent: Validated ParsedIntent

        Returns:
            ActionResult from the plugin
        """
        plugin = self._registry.get(intent.action)
        if plugin is None:
            logger.warning("executor.unknown_action", action=intent.action)
            return ActionResult(
                success=False,
                message=f"Unknown action: {intent.action}",
            )

        try:
            # Validate params against plugin's schema
            params = plugin.Params.model_validate(intent.params)
        except Exception as e:
            logger.warning(
                "executor.invalid_params",
                action=intent.action,
                error=str(e),
            )
            return ActionResult(
                success=False,
                message=f"Invalid parameters for {intent.action}: {e}",
            )

        try:
            logger.info("executor.running", action=intent.action, params=intent.params)
            result = await plugin.execute(params)
            logger.info(
                "executor.completed",
                action=intent.action,
                success=result.success,
                message=result.message,
            )
            return result
        except Exception as e:
            logger.error(
                "executor.failed",
                action=intent.action,
                error=str(e),
            )
            return ActionResult(success=False, message=f"Action failed: {e}")
