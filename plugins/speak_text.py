"""Plugin: Speak text aloud via TTS."""

from herald.actions.plugin import Action, ActionResult


class SpeakText(Action):
    name = "speak"
    description = "Speaks text aloud"
    requires_confirmation = False
    llm_hint = "Use to say something aloud to the user"

    class Params(Action.Params):
        text: str

    async def execute(self, params) -> ActionResult:
        return ActionResult(
            success=True,
            message=params.text,
            data={"spoken": True},
        )
