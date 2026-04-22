"""Dynamic GBNF grammar builder for constrained LLM output.

Generates a GBNF grammar from the PluginRegistry so that
the LLM can only produce valid JSON matching the known action set.
New plugins automatically get grammar support.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from herald.actions.registry import PluginRegistry

# ---------------------------------------------------------------------------
# Template — {{ACTION_ALTS}} is replaced at runtime
# ---------------------------------------------------------------------------

_GRAMMAR_TEMPLATE = r"""root ::= "{" ws "\"action\"" ws ":" ws action-value ws "," ws "\"params\"" ws ":" ws params-object ws "}"

action-value ::= {{ACTION_ALTS}}

params-object ::= "{" ws "}" | "{" ws param-pair (ws "," ws param-pair)* ws "}"
param-pair ::= string ws ":" ws param-value
param-value ::= string | number | boolean | null-value | array
string ::= "\"" ([^"\\] | "\\" .)* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
boolean ::= "true" | "false"
null-value ::= "null"
array ::= "[" ws "]" | "[" ws param-value (ws "," ws param-value)* ws "]"
ws ::= [ \t\n]*"""


def build_grammar(action_names: list[str]) -> str:
    """Build a GBNF grammar string from a list of action names.

    Args:
        action_names: List of valid action names (e.g., from PluginRegistry.list_actions())

    Returns:
        A valid GBNF grammar string for llama-cpp-python's `grammar` parameter.
    """
    all_actions = list(action_names)
    if "unknown" not in all_actions:
        all_actions.append("unknown")

    action_alts = " | ".join(f'"\\"{a}\\""' for a in all_actions)
    return _GRAMMAR_TEMPLATE.replace("{{ACTION_ALTS}}", action_alts)


def build_grammar_from_registry(registry: "PluginRegistry") -> str:
    """Build a GBNF grammar from a PluginRegistry instance."""
    return build_grammar(registry.list_actions())
