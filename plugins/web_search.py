"""Plugin: Search the web or open a website via default browser."""

from __future__ import annotations

import webbrowser
from urllib.parse import quote_plus

from herald.actions.plugin import Action, ActionResult


class WebSearch(Action):
    name = "web_search"
    description = "Searches the web or opens a website in the default browser"
    requires_confirmation = False
    llm_hint = (
        "Use when the user wants to search the web, check the weather, "
        "or open a website like YouTube, Gmail, Twitter, Reddit, Netflix, etc."
    )

    class Params(Action.Params):
        query: str

    async def execute(self, params: Params) -> ActionResult:
        query = params.query.strip()

        # If the query looks like a URL, open it directly
        if _is_url(query):
            url = query if query.startswith("http") else f"https://{query}"
            webbrowser.open(url)
            return ActionResult(success=True, message=f"Opening {url}")

        # Otherwise, search on Google
        url = f"https://www.google.com/search?q={quote_plus(query)}"
        webbrowser.open(url)
        return ActionResult(success=True, message=f"Searching: {query}")


def _is_url(text: str) -> bool:
    """Check if text looks like a URL (domain with TLD)."""
    text = text.lower().strip()
    tlds = [".com", ".org", ".net", ".io", ".dev", ".app", ".tv", ".me", ".co"]
    return any(text.endswith(tld) or f"{tld}/" in text for tld in tlds)
