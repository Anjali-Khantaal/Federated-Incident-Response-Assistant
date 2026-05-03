from __future__ import annotations

import dspy


class RunbookAnswer(dspy.Signature):
    """Answer an ops question using only the retrieved runbook context."""

    client_name = dspy.InputField(desc="The client or organization name.")
    predicted_intent = dspy.InputField(desc="Classifier prediction for the type of request.")
    escalation_team = dspy.InputField(desc="Team to contact if the suggested steps do not fix the issue.")
    retrieved_context = dspy.InputField(desc="Retrieved local runbook text. Use only this context.")
    question = dspy.InputField(desc="User question.")
    answer = dspy.OutputField(
        desc="A concise markdown answer with 2-4 steps, a brief rationale, and the escalation team."
    )


class IncidentResponseProgram(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.answer_question = dspy.ChainOfThought(RunbookAnswer)

    def forward(
        self,
        *,
        client_name: str,
        predicted_intent: str,
        escalation_team: str,
        retrieved_context: str,
        question: str,
    ):
        result = self.answer_question(
            client_name=client_name,
            predicted_intent=predicted_intent,
            escalation_team=escalation_team,
            retrieved_context=retrieved_context,
            question=question,
        )
        return dspy.Prediction(answer=result.answer)
