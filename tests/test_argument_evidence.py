"""Verify SDK-visible tool parameter evidence independently of executable values.

These fixtures never call a provider or execute a tool. They protect observation
ordering on successful repair, truncation, malformed structures and cancellation,
including object-shaped upstream values that have no original JSON source text.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import cast

import pytest
from purrcept_core.models import (
    JsonValue,
    Message,
    ModelRequest,
    ModelRequestError,
    ModelStreamCompleted,
    ModelStreamEvent,
    ModelStreamStarted,
    TextDelta,
    ToolCallDelta,
)

from purrcept_litellm import LiteLLMBackend
from purrcept_litellm._response import StreamAccumulator

from .helpers import CaptureCompletion


def _raw_response(arguments: object, *, finish: str = "tool_calls") -> dict[str, object]:
    """Keep provider-shaped parameters separate from any expected parse result."""
    return {
        "id": "response-evidence",
        "model": "fixture-model",
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "content": "visible answer",
                    "tool_calls": [
                        {
                            "id": "call-evidence",
                            "function": {"name": "lookup", "arguments": arguments},
                        }
                    ],
                },
            }
        ],
    }


def _calls(metadata: Mapping[str, JsonValue]) -> tuple[Mapping[str, JsonValue], ...]:
    """Read the frozen observation namespace exposed by Core metadata values."""
    namespace = cast(Mapping[str, JsonValue], metadata["purrcept_tool_arguments"])
    assert namespace["source"] == "litellm"
    return cast(tuple[Mapping[str, JsonValue], ...], namespace["calls"])


async def test_final_response_emits_original_parameters_once_before_completion() -> None:
    """Repair affects executable parameters while observation retains exact text."""
    original = '{"query": "00123",}'
    events: list[ModelStreamEvent] = []
    result = await LiteLLMBackend(completion=CaptureCompletion(_raw_response(original))).generate(
        ModelRequest((Message.user("lookup"),)), model="fixture", emit=events.append
    )

    assert result.tool_calls[0].arguments == {"query": "00123"}
    assert [type(event) for event in events] == [
        ModelStreamStarted,
        ToolCallDelta,
        TextDelta,
        ModelStreamCompleted,
    ]
    parameters = cast(ToolCallDelta, events[1])
    assert parameters.arguments_delta == original
    assert parameters.tool_call_id == result.tool_calls[0].id
    record = _calls(result.provider_metadata)[0]
    assert record["index"] == 0
    assert record["tool_call_id"] == "call-evidence"
    assert record["input_form"] == "string"
    assert record["arguments"] == original
    assert record["generation_complete"] is True


@pytest.mark.parametrize("arguments", ['{"query":"unfinished', "[]", "not json"])
async def test_invalid_final_response_retains_available_parameters(arguments: str) -> None:
    """Neither length rejection nor non-object repair erases preceding evidence."""
    finish = "length" if arguments.startswith("{") else "tool_calls"
    events: list[ModelStreamEvent] = []
    with pytest.raises(ModelRequestError):
        await LiteLLMBackend(
            completion=CaptureCompletion(_raw_response(arguments, finish=finish))
        ).generate(ModelRequest((Message.user("lookup"),)), model="fixture", emit=events.append)

    assert [type(event) for event in events] == [ModelStreamStarted, ToolCallDelta]
    assert cast(ToolCallDelta, events[1]).arguments_delta == arguments
    started = cast(ModelStreamStarted, events[0])
    assert _calls(started.provider_metadata)[0]["generation_complete"] is (finish != "length")


async def test_parser_failure_keeps_evidence_and_original_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An error in the existing one-pass repair is reported after material delivery."""
    import purrcept_litellm._response as mapping

    def fail(arguments: str) -> object:
        del arguments
        raise ValueError("synthetic repair failure")

    monkeypatch.setattr(mapping, "repair_json_loads", fail)
    events: list[ModelStreamEvent] = []
    with pytest.raises(ModelRequestError, match="could not be repaired") as error:
        await LiteLLMBackend(completion=CaptureCompletion(_raw_response("original"))).generate(
            ModelRequest((Message.user("lookup"),)), model="fixture", emit=events.append
        )
    assert isinstance(error.value.__cause__, ValueError)
    assert cast(ToolCallDelta, events[1]).arguments_delta == "original"
    assert not any(isinstance(event, ModelStreamCompleted) for event in events)


@pytest.mark.parametrize("finish", ["tool_calls", "length"])
async def test_object_parameters_are_marked_as_objects(finish: str) -> None:
    """A JSON projection event must not claim that upstream supplied source text."""
    raw_arguments = {"query": "00123"}
    events: list[ModelStreamEvent] = []
    backend = LiteLLMBackend(
        completion=CaptureCompletion(_raw_response(raw_arguments, finish=finish))
    )
    request = ModelRequest((Message.user("lookup"),))
    if finish == "length":
        with pytest.raises(ModelRequestError, match="output token limit"):
            await backend.generate(request, model="fixture", emit=events.append)
    else:
        result = await backend.generate(request, model="fixture", emit=events.append)
        assert result.tool_calls[0].arguments == raw_arguments
    started = cast(ModelStreamStarted, events[0])
    record = _calls(started.provider_metadata)[0]
    assert record["input_form"] == "object"
    assert record["arguments"] == raw_arguments
    assert cast(ToolCallDelta, events[1]).arguments_delta == '{"query":"00123"}'


async def test_malformed_tool_identity_does_not_hide_neighboring_parameters() -> None:
    """All available tool materials are observed before any executable tool is built."""
    raw = _raw_response("first")
    choices = cast(list[dict[str, object]], raw["choices"])
    message = cast(dict[str, object], choices[0]["message"])
    message["tool_calls"] = [
        {"id": "first", "function": {"arguments": "first"}},
        {"id": "second", "function": {"name": "lookup", "arguments": "second"}},
    ]
    events: list[ModelStreamEvent] = []
    with pytest.raises(ModelRequestError, match="no function name"):
        await LiteLLMBackend(completion=CaptureCompletion(raw)).generate(
            ModelRequest((Message.user("lookup"),)), model="fixture", emit=events.append
        )
    parameters = [event for event in events if isinstance(event, ToolCallDelta)]
    assert [(event.index, event.tool_call_id, event.arguments_delta) for event in parameters] == [
        (0, "first", "first"),
        (1, "second", "second"),
    ]


@pytest.mark.parametrize("arguments", [7, True, [1, "raw"]])
async def test_unsupported_json_form_is_retained_without_becoming_executable(
    arguments: JsonValue,
) -> None:
    """Structurally invalid JSON parameters remain exact evidence of the failure."""
    events: list[ModelStreamEvent] = []
    with pytest.raises(ModelRequestError, match="JSON object or string"):
        await LiteLLMBackend(completion=CaptureCompletion(_raw_response(arguments))).generate(
            ModelRequest((Message.user("lookup"),)), model="fixture", emit=events.append
        )
    assert len(events) == 1
    record = _calls(cast(ModelStreamStarted, events[0]).provider_metadata)[0]
    assert record["input_form"] == "unsupported"
    assert record["arguments"] == ((1, "raw") if isinstance(arguments, list) else arguments)
    assert "unavailable_reason" not in record


@pytest.mark.parametrize(
    ("arguments", "reason"),
    [(object(), "not_json_representable"), (float("nan"), "non_finite_or_cyclic_value")],
)
async def test_non_json_parameters_mark_the_evidence_gap(arguments: object, reason: str) -> None:
    """Unavailable raw values have a reason rather than a fabricated repr or JSON."""
    events: list[ModelStreamEvent] = []
    with pytest.raises(ModelRequestError, match="JSON object or string"):
        await LiteLLMBackend(completion=CaptureCompletion(_raw_response(arguments))).generate(
            ModelRequest((Message.user("lookup"),)), model="fixture", emit=events.append
        )
    assert len(events) == 1
    record = _calls(cast(ModelStreamStarted, events[0]).provider_metadata)[0]
    assert record["unavailable_reason"] == reason
    assert "arguments" not in record


async def test_observer_cancellation_has_no_successful_terminal_event() -> None:
    """Cancellation during material delivery prevents repair and terminal completion."""
    events: list[ModelStreamEvent] = []

    def observe(event: ModelStreamEvent) -> None:
        events.append(event)
        if isinstance(event, ToolCallDelta):
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await LiteLLMBackend(completion=CaptureCompletion(_raw_response("original"))).generate(
            ModelRequest((Message.user("lookup"),)), model="fixture", emit=observe
        )
    assert [type(event) for event in events] == [ModelStreamStarted, ToolCallDelta]


def test_real_stream_fragments_keep_indices_and_original_text() -> None:
    """Interleaved stream tools retain their own material and final parsed values."""
    accumulator = StreamAccumulator("fixture")
    observed: list[ToolCallDelta] = []
    for index, tool_id, fragment in [
        (1, "second", '{"query": "two'),
        (0, "first", '{"query":"one"}'),
        (1, "second", '",}'),
    ]:
        events = accumulator.ingest(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": index,
                                    "id": tool_id,
                                    "function": {"name": "lookup", "arguments": fragment},
                                }
                            ]
                        }
                    }
                ]
            }
        )
        observed.extend(event for event in events if isinstance(event, ToolCallDelta))
    accumulator.ingest({"choices": [{"finish_reason": "tool_calls"}]})
    result = accumulator.complete()
    assert [event.index for event in observed] == [1, 0, 1]
    assert [dict(tool.arguments) for tool in result.tool_calls] == [
        {"query": "one"},
        {"query": "two"},
    ]
    records = _calls(result.provider_metadata)
    assert [record["tool_call_id"] for record in records] == ["first", "second"]
    assert records[1]["arguments"] == '{"query": "two",}'
    assert records[1]["input_form"] == "string"
