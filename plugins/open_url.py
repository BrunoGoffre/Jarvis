"""Plugin: Open a URL in a specific browser."""

import subprocess

from herald.actions.plugin import Action, ActionResult

CREATE_NO_WINDOW = 0x08000000

# Browser executable names
BROWSERS = {
    "brave": "brave",
    "chrome": "chrome",
    "firefox": "firefox",
    "edge": "msedge",
}


class OpenUrl(Action):
    name = "open_url"
    description = "Opens a URL in a specific browser"
    requires_confirmation = False
    llm_hint = "Use when opening a specific URL in a browser"

    class Params(Action.Params):
        url: str
        browser: str = "brave"
        new_window: bool = False  # Open in a new window instead of a tab

    async def execute(self, params) -> ActionResult:
        browser_cmd = BROWSERS.get(params.browser.lower(), params.browser)

        try:
            if params.new_window:
                # Open in new window using --new-window flag (works with Chrome/Brave/Edge)
                from herald.actions.plugin import ActionResult as AR
                import shutil
                # Find browser executable
                browser_path = shutil.which(browser_cmd)
                if browser_path:
                    subprocess.Popen(
                        [browser_path, "--new-window", params.url],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=CREATE_NO_WINDOW,
                    )
                else:
                    # Fallback: use start with --new-window
                    subprocess.Popen(
                        ["cmd", "/c", "start", browser_cmd, "--new-window", params.url],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        stdin=subprocess.DEVNULL,
                        creationflags=CREATE_NO_WINDOW,
                        shell=False,
                    )
            else:
                subprocess.Popen(
                    ["cmd", "/c", "start", browser_cmd, params.url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=CREATE_NO_WINDOW,
                    shell=False,
                )
            return ActionResult(
                success=True,
                message=f"Opened {params.url}",
            )
        except Exception as e:
            return ActionResult(success=False, message=f"Could not open URL: {e}")
