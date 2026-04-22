"""Plugin discovery and registration."""

from __future__ import annotations

import importlib
import json
import pkgutil
from pathlib import Path

import structlog

from herald.actions.plugin import Action

logger = structlog.get_logger()


class PluginRegistry:
    """Discovers, loads, and manages action plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, Action] = {}

    def discover(self, plugins_dir: Path) -> None:
        """Scan a directory for Action subclasses and register them."""
        if not plugins_dir.exists():
            logger.warning("registry.dir_not_found", path=str(plugins_dir))
            return

        import sys
        # Add plugins dir to sys.path temporarily for imports
        str_path = str(plugins_dir)
        if str_path not in sys.path:
            sys.path.insert(0, str_path)

        for finder, name, _ in pkgutil.iter_modules([str_path]):
            try:
                module = importlib.import_module(name)
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if (
                        isinstance(attr, type)
                        and issubclass(attr, Action)
                        and attr is not Action
                        and hasattr(attr, "name")
                    ):
                        plugin = attr()
                        self._plugins[plugin.name] = plugin
                        logger.info("registry.loaded", plugin=plugin.name)
            except Exception as e:
                logger.error("registry.load_failed", module=name, error=str(e))

    def get(self, action_name: str) -> Action | None:
        """Get a plugin by action name."""
        return self._plugins.get(action_name)

    def list_actions(self) -> list[str]:
        """List all registered action names."""
        return list(self._plugins.keys())

    def build_actions_schema(self) -> str:
        """Build a human-readable schema of all actions for the LLM prompt."""
        lines = []
        for plugin in self._plugins.values():
            schema = plugin.to_llm_schema()
            params_json = json.dumps(schema["parameters"], indent=2)
            lines.append(
                f"- {schema['name']}: {schema['description']}\n"
                f"  Hint: {schema['hint']}\n"
                f"  Parameters: {params_json}"
            )
        return "\n\n".join(lines)

    @property
    def count(self) -> int:
        return len(self._plugins)
