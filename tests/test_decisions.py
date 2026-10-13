"""Verify portable decision mappings, validation, and borrowed transport ownership."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from typing import cast

import pytest
from purrcept_core.models import (
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    DecisionRefusal,
    DecisionRequest,
    DecisionResponseError,
    ImageBlock,
    ImageBytes,
    ImageUrl,
    JsonValue,
    ModelError,
    ModelRequestError,
    PredicateAnswer,
    PredicateQuestion,
    ScoreAnswer,
    ScoreLevel,
    ScoreQuestion,
    TextBlock,
)

from purrcept_litellm import DecisionCallable, LiteLLMDecisionBackend, LiteLLMDecisionConfig
from purrcept_litellm._decision import compile_decision, convert_decision


def request() -> DecisionRequest:
    return DecisionRequest(
        "ticket",
        (
            PredicateQuestion("refund", "Refund requested?"),
            ChoiceQuestion(
                "human", "Needs human?", (ChoiceOption(True, "dispute"), ChoiceOption(False))
            ),
            ScoreQuestion(
                "urgency", "Rate urgency.", (ScoreLevel("low"), ScoreLevel("high", "urgent"))
            ),
            PredicateQuestion("restricted", "Evaluate restricted content."),
        ),
    )


def raw_response() -> dict[str, object]:
    return {
        "model": "actual-model",
        "answers": [
            {"type": "predicate", "name": "refund", "probability": 0.9},
            {
                "type": "choice",
                "name": "human",
                "choice": True,
                "confidence": 0.8,
                "probabilities": [
                    {"value": True, "probability": 0.9},
                    {"value": False, "probability": 0.1},
                ],
            },
            {
                "type": "score",
                "name": "urgency",
                "score": 0.3,
                "confidence": 0.4,
                "probabilities": [
                    {"value": 0, "label": "low", "probability": 0.7},
                    {"value": 1, "label": "high", "probability": 0.3},
                ],
            },
            {"type": "refusal", "name": "restricted"},
        ],
        "usage": {
            "input_tokens": 40,
            "output_tokens": 7,
            "input_tokens_details": {"cached_tokens": 5, "cache_write_tokens": 2},
            "output_tokens_details": {"reasoning_tokens": 1},
        },
    }


class CaptureDecision:
    def __init__(self, result: object = None) -> None:
        self.result = raw_response() if result is None else result
        self.payloads: list[dict[str, object]] = []

    async def __call__(self, **kwargs: object) -> object:
        self.payloads.append(kwargs)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


async def test_mapping_and_concurrent_isolation() -> None:
    capture = CaptureDecision()
    callback = object()
    backend = LiteLLMDecisionBackend(
        api_key="secret",
        api_base="https://example.org/v1",
        timeout=5,
        default_options={"safety_identifier": "default"},
        callbacks=[callback],
        decision=capture,
    )
    req = DecisionRequest(
        request().input,
        request().questions,
        metadata={"trace": "x"},
        provider_options={"purrcept_litellm": {"safety_identifier": "override"}},
    )
    results = await asyncio.gather(
        *(backend.decide(req, model="typesafe/jev-latest") for _ in range(2))
    )
    assert backend.callbacks == (callback,)
    assert backend.config.timeout == 5
    assert "secret" not in repr(backend.config)
    first, second = capture.payloads
    assert first["input"] == "ticket"
    assert first["model"] == "typesafe/jev-latest"
    assert first["metadata"] == {"trace": "x"}
    assert first["safety_identifier"] == "override"
    assert first["api_key"] == "secret"
    assert first["api_base"] == "https://example.org/v1"
    assert "stream" not in first
    assert first["success_callback"] is not second["success_callback"]
    assert first["failure_callback"] is not second["failure_callback"]
    assert first["questions"] == [
        {"name": "refund", "instructions": "Refund requested?", "type": "predicate"},
        {
            "name": "human",
            "instructions": "Needs human?",
            "type": "choice",
            "choices": [{"value": True, "description": "dispute"}, {"value": False}],
        },
        {
            "name": "urgency",
            "instructions": "Rate urgency.",
            "type": "score",
            "levels": [{"label": "low"}, {"label": "high", "description": "urgent"}],
        },
        {"name": "restricted", "instructions": "Evaluate restricted content.", "type": "predicate"},
    ]
    result = results[0]
    assert isinstance(result.answer("refund"), PredicateAnswer)
    choice = result.answer("human")
    assert isinstance(choice, ChoiceAnswer) and choice.choice is True
    assert isinstance(result.answer("urgency"), ScoreAnswer)
    assert isinstance(result.answer("restricted"), DecisionRefusal)
    assert result.usage is not None and result.usage.total_tokens == 47
    assert result.usage.cached_input_tokens == 5
    assert result.usage.cache_write_input_tokens == 2
    assert result.usage.reasoning_tokens == 1
    with pytest.raises(FrozenInstanceError):
        backend.config.timeout = 7  # pyright: ignore[reportAttributeAccessIssue]


def test_image_mapping_preserves_order_and_bytes() -> None:
    req = DecisionRequest(
        (
            TextBlock("before"),
            ImageBlock(ImageUrl("https://example.org/p.png")),
            ImageBlock(ImageBytes(b"png", "image/png"), alt_text="caption"),
            TextBlock("after"),
        ),
        (PredicateQuestion("q", "?"),),
    )
    payload = compile_decision(req, model="openai/model", config=LiteLLMDecisionConfig())
    assert payload["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "before"},
                {"type": "input_image", "image_url": "https://example.org/p.png"},
                {"type": "input_text", "text": "caption"},
                {"type": "input_image", "image_url": "data:image/png;base64,cG5n"},
                {"type": "input_text", "text": "after"},
            ],
        }
    ]


@pytest.mark.parametrize(
    "build",
    [
        lambda: LiteLLMDecisionConfig(timeout=-1),
        lambda: LiteLLMDecisionConfig(default_options={"input": "override"}),
        lambda: LiteLLMDecisionConfig(default_options=cast(dict[str, JsonValue], [])),
        lambda: LiteLLMDecisionBackend(decision=cast(DecisionCallable, 1)),
        lambda: compile_decision(
            cast(DecisionRequest, None), model="m", config=LiteLLMDecisionConfig()
        ),
        lambda: compile_decision(request(), model="", config=LiteLLMDecisionConfig()),
        lambda: compile_decision(
            DecisionRequest("x", tuple(PredicateQuestion(str(i), "?") for i in range(129))),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
        lambda: compile_decision(
            DecisionRequest(
                "x", (ChoiceQuestion("q", "?", (ChoiceOption(True), ChoiceOption("true"))),)
            ),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
        lambda: compile_decision(
            DecisionRequest(
                "x", (ChoiceQuestion("q", "?", tuple(ChoiceOption(str(i)) for i in range(256))),)
            ),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
        lambda: compile_decision(
            DecisionRequest(
                "x", (ScoreQuestion("q", "?", tuple(ScoreLevel(str(i)) for i in range(11))),)
            ),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
        lambda: compile_decision(
            DecisionRequest(
                (ImageBlock(ImageUrl("https://example.org/p.png")),) * 129,
                (PredicateQuestion("q", "?"),),
            ),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
        lambda: compile_decision(
            DecisionRequest(
                "x",
                (PredicateQuestion("q", "?"),),
                provider_options={"purrcept_litellm": {"callbacks": []}},
            ),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
        lambda: compile_decision(
            DecisionRequest(
                "x", (PredicateQuestion("q", "?"),), provider_options={"purrcept_litellm": "bad"}
            ),
            model="m",
            config=LiteLLMDecisionConfig(),
        ),
    ],
)
def test_invalid_configuration_or_request(build: Callable[[], object]) -> None:
    with pytest.raises((TypeError, ValueError, ModelRequestError)):
        build()


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"answers": [{"name": "q", "type": "unknown"}]},
        {"answers": [{"name": "refund", "type": "predicate", "probability": float("nan")}]},
        {"answers": [{"name": "refund", "type": "predicate", "probability": True}]},
        {"answers": [{"name": "wrong", "type": "refusal"}]},
        {
            "answers": [{"name": "refund", "type": "predicate", "probability": 1}],
            "usage": {"input_tokens": "1", "output_tokens": 0},
        },
    ],
)
def test_invalid_normalized_response(raw: object) -> None:
    with pytest.raises(DecisionResponseError):
        convert_decision(raw, request=request(), requested_model="m")


def test_unknown_usage_and_model_fallback() -> None:
    raw = raw_response()
    del raw["usage"]
    del raw["model"]
    result = convert_decision(raw, request=request(), requested_model="fallback")
    assert result.usage is None and result.model == "fallback"


@pytest.mark.parametrize(
    "error", [ModelRequestError("invalid"), RuntimeError("sdk failed"), asyncio.CancelledError()]
)
async def test_injected_errors(error: BaseException) -> None:
    backend = LiteLLMDecisionBackend(decision=CaptureDecision(error))
    expected = asyncio.CancelledError if isinstance(error, asyncio.CancelledError) else ModelError
    with pytest.raises(expected):
        await backend.decide(request(), model="m")
