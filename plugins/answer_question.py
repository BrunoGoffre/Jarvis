"""Plugin: Answer questions using the local LLM."""

from herald.actions.plugin import Action, ActionResult


class AnswerQuestion(Action):
    name = "answer_question"
    description = "Answers a question spoken by the user"
    requires_confirmation = False
    llm_hint = (
        "Use when the user asks a question that can be answered directly, "
        "like 'what time is it', 'how much is 5+3', 'what day is today', "
        "'tell me a joke', 'who invented the telephone', etc."
    )

    class Params(Action.Params):
        question: str
        answer: str

    async def execute(self, params) -> ActionResult:
        return ActionResult(
            success=True,
            message=params.answer,
            data={"question": params.question, "spoken": True},
        )
