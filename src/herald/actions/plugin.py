"""Base Action class and plugin protocol."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from pydantic import BaseModel


class ActionResult(BaseModel):
    success: bool
    message: str
    data: dict[str, object] | None = None


class Action(ABC):
    """Base class for all Herald action plugins.

    Plugins set `requires_confirmation = True` only for destructive/irreversible
    actions (file deletion, OS config changes, credential modifications, etc.).
    Everything else executes immediately — the user just asked for it.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    requires_confirmation: ClassVar[bool] = False
    llm_hint: ClassVar[str]

    class Params(BaseModel):
        """Override in subclasses to define action parameters."""

    @abstractmethod
    async def execute(self, params: Params) -> ActionResult:
        """Execute the action. Must be implemented by plugins."""
        ...

    def to_llm_schema(self) -> dict[str, object]:
        """Generate schema description for the LLM system prompt."""
        return {
            "name": self.name,
            "description": self.description,
            "hint": self.llm_hint,
            "parameters": self.Params.model_json_schema(),
        }
