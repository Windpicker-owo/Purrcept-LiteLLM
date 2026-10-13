"""Ask three independent questions about one ticket through a visible Decide effect.

Set TYPESAFE_API_KEY or OPENAI_API_KEY and optionally PURRCEPT_DECISION_MODEL.
The example prints typed answers, leaving routing thresholds to the application.
"""

import asyncio
import os

from purrcept_core import AgentDriver, AgentFlow, InlineExecutor, perform
from purrcept_core.models import (
    ChoiceOption,
    ChoiceQuestion,
    DecisionModel,
    DecisionRequest,
    DecisionResponse,
    PredicateQuestion,
    ScoreLevel,
    ScoreQuestion,
)

from purrcept_litellm import LiteLLMDecisionBackend


def assess(model: DecisionModel) -> AgentFlow[DecisionResponse]:
    """Describe one request; every question evaluates the same evidence independently."""
    request = DecisionRequest(
        "I was charged twice and need a refund today.",
        (
            PredicateQuestion("refund", "Is the customer asking for a refund?"),
            ChoiceQuestion(
                "team",
                "Which team should receive the ticket?",
                (
                    ChoiceOption("billing", "Payments and refunds"),
                    ChoiceOption("support", "Product support"),
                ),
            ),
            ScoreQuestion(
                "urgency",
                "How urgent is the request?",
                (
                    ScoreLevel("low", "No time constraint"),
                    ScoreLevel("high", "Action needed today"),
                ),
            ),
        ),
    )
    return (yield from perform(model.decide(request)))


async def main() -> None:
    """Bind runtime configuration and execute using the standard Core driver."""
    model = DecisionModel(
        LiteLLMDecisionBackend(timeout=30),
        os.environ.get("PURRCEPT_DECISION_MODEL", "typesafe/jev-latest"),
    )
    response = await AgentDriver(InlineExecutor()).run(assess(model), host=None)
    for answer in response.answers:
        print(answer)
    print("Usage:", response.usage)


if __name__ == "__main__":
    asyncio.run(main())
