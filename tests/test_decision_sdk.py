"""Exercise pinned LiteLLM provider conversions with mocked HTTP, never provider credentials."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from typing import cast

import httpx
import pytest
from purrcept_core.models import (
    ChoiceAnswer,
    DecisionRefusal,
    DecisionRequest,
    DecisionResponseError,
    ImageBlock,
    ImageBytes,
    ModelAuthenticationError,
    ModelRequestError,
    PredicateQuestion,
)

from purrcept_litellm import LiteLLMDecisionBackend

from .test_decisions import raw_response, request


@pytest.mark.parametrize("capture_content", ["NO_CONTENT", "SPAN_ONLY"])
async def test_real_otel_decision_content_policy(
    monkeypatch: pytest.MonkeyPatch,
    capture_content: str,
) -> None:
    import opentelemetry.sdk.trace.export as exporters
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from purrcept_litellm import (
        LiteLLMOpenTelemetryConfig,
        OpenTelemetryCaptureMode,
        create_opentelemetry_callback,
    )

    raw = raw_response()
    raw["usage"] = {"input_tokens": 42, "output_tokens": 0, "total_tokens": 42}
    mock_http(monkeypatch, raw)
    exporter = InMemorySpanExporter()

    def create_exporter(**kwargs: object) -> InMemorySpanExporter:
        return exporter

    monkeypatch.setattr(exporters, "ConsoleSpanExporter", create_exporter)
    callback = create_opentelemetry_callback(
        LiteLLMOpenTelemetryConfig(
            capture_message_content=cast(OpenTelemetryCaptureMode, capture_content),
        )
    )
    try:
        await asyncio.wait_for(
            LiteLLMDecisionBackend(api_key="test", callbacks=[callback]).decide(
                request(), model="openai/gpt-6-luna"
            ),
            5,
        )
        assert callback.force_flush(5000)
    finally:
        callback.shutdown()
    spans = exporter.get_finished_spans()
    assert spans
    exported = json.dumps([dict(span.attributes or {}) for span in spans])
    if capture_content == "SPAN_ONLY":
        assert "ticket" in exported and "Refund requested?" in exported
        assert "input.value" in exported and "output.value" in exported
        assert "restricted" in exported
        attributes = next(
            dict(span.attributes or {})
            for span in spans
            if "input.value" in (span.attributes or {})
        )
        evidence = json.loads(str(attributes["input.value"]))
        assert evidence["input"] == "ticket"
        assert evidence["questions"][0]["name"] == "refund"
        answers = json.loads(str(attributes["output.value"]))
        assert answers[0]["probability"] == 0.9
    else:
        assert "ticket" not in exported and "Refund requested?" not in exported
        assert "input.value" not in exported and "output.value" not in exported


class Callback:
    def __init__(self) -> None:
        self.success: list[Mapping[str, object]] = []
        self.failure: list[Mapping[str, object]] = []

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        await asyncio.sleep(0)
        self.success.append(kwargs)

    def log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        self.failure.append(kwargs)


def mock_http(
    monkeypatch: pytest.MonkeyPatch, payload: object, status: int = 200
) -> list[httpx.Request]:
    captured: list[httpx.Request] = []

    async def send(
        client: httpx.AsyncClient,
        req: httpx.Request,
        **kwargs: object,
    ) -> httpx.Response:
        captured.append(req)
        return httpx.Response(status, json=payload, request=req)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return captured


async def test_openai_sdk_round_trip_with_joined_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = raw_response()
    raw["usage"] = {"input_tokens": 42, "output_tokens": 0, "total_tokens": 42}
    captured = mock_http(monkeypatch, raw)
    callback = Callback()
    backend = LiteLLMDecisionBackend(api_key="test-key", callbacks=[callback])
    result = await asyncio.wait_for(backend.decide(request(), model="openai/gpt-6-luna"), 5)
    assert captured[0].url.path == "/v1/decisions"
    assert captured[0].headers["authorization"] == "Bearer test-key"
    body = json.loads(captured[0].content)
    assert body["input"] == "ticket" and body["questions"][1]["choices"][0]["value"] is True
    assert result.model == "actual-model"
    assert len(callback.success) == 1 and not callback.failure
    assert callback.success[0]["call_type"] == "adecisions"


@pytest.mark.parametrize("complete_probabilities", [False, True])
async def test_jev_sdk_converts_types_without_inventing_missing_probabilities(
    monkeypatch: pytest.MonkeyPatch,
    complete_probabilities: bool,
) -> None:
    captured = mock_http(
        monkeypatch,
        {
            "model": "jev-1.13.0",
            "usage": {"input_tokens": 20, "output_tokens": 3},
            "answers": {
                "refund": {"type": "noul", "noul": 0.8},
                "human": {
                    "type": "choice",
                    "choice": "true",
                    "confidence": 1,
                    "probabilities": {"true": 1, "false": 0}
                    if complete_probabilities
                    else {"true": 1},
                },
                "urgency": {
                    "type": "score",
                    "score": 0,
                    "confidence": 1,
                    "legend": {"0": "low", "1": "high"},
                    "probabilities": {"0": 1, "1": 0},
                },
                # Missing answers become refusals, but missing probabilities are
                # no longer fabricated as zero by the current SDK.
            },
        },
    )
    backend = LiteLLMDecisionBackend(api_key="test-key")
    if not complete_probabilities:
        with pytest.raises(DecisionResponseError, match="declared options"):
            await asyncio.wait_for(backend.decide(request(), model="typesafe/jev-latest"), 5)
        return
    result = await asyncio.wait_for(backend.decide(request(), model="typesafe/jev-latest"), 5)
    assert captured[0].url.path == "/v1/systemone"
    body = json.loads(captured[0].content)
    assert body["state"] == "ticket"
    assert body["questions"]["refund"]["type"] == "noul"
    assert body["questions"]["human"]["criteria"] == {"true": "dispute", "false": None}
    choice = result.answer("human")
    assert isinstance(choice, ChoiceAnswer) and choice.choice is True
    assert choice.probabilities[1].probability == 0
    assert isinstance(result.answer("restricted"), DecisionRefusal)
    assert result.usage is not None and result.usage.output_tokens == 3


async def test_sdk_type_mismatch_becomes_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_http(
        monkeypatch,
        {
            "model": "luna",
            "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
            "answers": [
                {"type": "predicate", "name": "refund", "probability": 1},
                {"type": "predicate", "name": "human", "probability": 1},
            ],
        },
    )
    result = await LiteLLMDecisionBackend(api_key="test").decide(
        request(), model="openai/gpt-6-luna"
    )
    assert all(isinstance(answer, DecisionRefusal) for answer in result.answers[1:])


async def test_sdk_concurrent_calls_join_their_own_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shared observer receives both calls before either owning loop is closed."""
    import litellm

    before = (
        tuple(cast(list[object], vars(litellm)["success_callback"])),
        tuple(cast(list[object], vars(litellm)["failure_callback"])),
    )
    raw = raw_response()
    raw["usage"] = {"input_tokens": 42, "output_tokens": 0, "total_tokens": 42}
    captured = mock_http(monkeypatch, raw)
    callback = Callback()
    backend = LiteLLMDecisionBackend(api_key="test", callbacks=[callback])
    results = await asyncio.wait_for(
        asyncio.gather(
            backend.decide(request(), model="openai/gpt-6-luna"),
            backend.decide(request(), model="openai/gpt-6-luna"),
        ),
        5,
    )
    assert len(results) == len(captured) == len(callback.success) == 2
    assert (
        tuple(cast(list[object], vars(litellm)["success_callback"])),
        tuple(cast(list[object], vars(litellm)["failure_callback"])),
    ) == before


async def test_invalid_response_still_joins_sdk_success_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local contract rejection occurs after HTTP success and must not strand its callback."""
    mock_http(
        monkeypatch,
        {
            "model": "luna",
            "answers": [{"type": "predicate", "name": "q", "probability": 2}],
            "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
        },
    )
    callback = Callback()
    backend = LiteLLMDecisionBackend(api_key="test", callbacks=[callback])
    with pytest.raises(DecisionResponseError):
        await asyncio.wait_for(
            backend.decide(
                DecisionRequest("input", (PredicateQuestion("q", "?"),)),
                model="openai/gpt-6-luna",
            ),
            5,
        )
    assert len(callback.success) == 1


async def test_jev_image_rejected_before_http_and_failure_callback_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = mock_http(monkeypatch, {})
    callback = Callback()
    backend = LiteLLMDecisionBackend(api_key="test", callbacks=[callback])
    req = DecisionRequest(
        (ImageBlock(ImageBytes(b"png", "image/png")),), (PredicateQuestion("q", "?"),)
    )
    with pytest.raises(ModelRequestError):
        await asyncio.wait_for(backend.decide(req, model="typesafe/jev-latest"), 5)
    assert not captured and len(callback.failure) == 1


async def test_sdk_auth_failure_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_http(
        monkeypatch, {"error": {"message": "invalid key", "type": "authentication_error"}}, 401
    )
    callback = Callback()
    backend = LiteLLMDecisionBackend(api_key="test", callbacks=[callback])
    with pytest.raises(ModelAuthenticationError):
        await asyncio.wait_for(backend.decide(request(), model="openai/gpt-6-luna"), 5)
    assert len(callback.failure) == 1


async def test_sdk_cancellation_releases_callback_barrier(monkeypatch: pytest.MonkeyPatch) -> None:
    async def send(
        client: httpx.AsyncClient, req: httpx.Request, **kwargs: object
    ) -> httpx.Response:
        raise asyncio.CancelledError()

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            LiteLLMDecisionBackend(api_key="test", callbacks=[Callback()]).decide(
                request(), model="openai/gpt-6-luna"
            ),
            5,
        )


async def test_openai_image_and_safety_identifier(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = {
        "model": "luna",
        "answers": [{"type": "predicate", "name": "q", "probability": 1}],
        "usage": {"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
    }
    captured = mock_http(monkeypatch, raw)
    req = DecisionRequest(
        (ImageBlock(ImageBytes(b"png", "image/png")),),
        (PredicateQuestion("q", "?"),),
        provider_options={"purrcept_litellm": {"safety_identifier": "end-user"}},
    )
    await LiteLLMDecisionBackend(api_key="test").decide(req, model="openai/gpt-6-luna")
    body = cast(dict[str, object], json.loads(captured[0].content))
    assert body["safety_identifier"] == "end-user"
    assert "data:image/png;base64,cG5n" in captured[0].content.decode()
