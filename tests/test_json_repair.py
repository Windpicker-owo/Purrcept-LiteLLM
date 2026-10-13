"""Verify model argument repair after stream assembly and object validation.

The fixtures never call a model or execute a tool. Original argument fragments
remain observable, while complete responses expose repaired argument objects.
"""

from __future__ import annotations

import pytest
from purrcept_core.models import ModelRequestError, ToolCallDelta

from purrcept_litellm._response import StreamAccumulator, convert_response


def test_repair_failure_is_a_request_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A parser failure must not leak or become an empty executable argument object."""
    import purrcept_litellm._response as mapping

    def fail(value: str) -> object:
        raise ValueError("invalid parser input")

    monkeypatch.setattr(mapping, "repair_json_loads", fail)
    with pytest.raises(ModelRequestError, match="could not be repaired") as captured:
        convert_response(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "lookup", "arguments": "invalid"}},
                            ]
                        }
                    }
                ]
            },
            requested_model="fixture",
        )
    assert isinstance(captured.value.__cause__, ValueError)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize(
    "arguments",
    [
        '```json\n{"query":"00123"}\n```',
        "{query: '00123',}",
        'Here are the arguments:\n{"query":"00123"}',
        '{"query":"00123"',
    ],
)
def test_tool_arguments_are_repaired_once_complete(arguments: str, streamed: bool) -> None:
    """Syntax repair preserves quoted identifiers and leaves stream deltas untouched."""
    if streamed:
        accumulator = StreamAccumulator("fixture")
        fragments = (arguments[:8], arguments[8:])
        observed: list[str] = []
        for fragment in fragments:
            events = accumulator.ingest(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call",
                                        "function": {"name": "lookup", "arguments": fragment},
                                    }
                                ]
                            }
                        }
                    ]
                }
            )
            observed.extend(e.arguments_delta for e in events if isinstance(e, ToolCallDelta))
        accumulator.ingest({"choices": [{"finish_reason": "tool_calls"}]})
        response = accumulator.complete()
        assert "".join(observed) == arguments
    else:
        response = convert_response(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call",
                                    "function": {"name": "lookup", "arguments": arguments},
                                }
                            ]
                        },
                    }
                ]
            },
            requested_model="fixture",
        )
    assert response.tool_calls[0].arguments == {"query": "00123"}


@pytest.mark.parametrize("arguments", ["not json", "[]", '{"a":1} {"b":2}'])
def test_repair_cannot_turn_non_objects_into_tool_arguments(arguments: str) -> None:
    """Multiple objects are not silently reduced to an arbitrary executable call."""
    with pytest.raises(ModelRequestError, match="decode to an object"):
        convert_response(
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {"name": "lookup", "arguments": arguments},
                                }
                            ]
                        },
                    }
                ]
            },
            requested_model="fixture",
        )


@pytest.mark.parametrize("streamed", [False, True])
def test_output_limit_is_not_repaired_into_a_tool_call(streamed: bool) -> None:
    """A provider-declared truncated response must not become an executable object."""
    tool = {"index": 0, "function": {"name": "lookup", "arguments": '{"query":"partial'}}
    with pytest.raises(ModelRequestError, match="output token limit"):
        if streamed:
            accumulator = StreamAccumulator("fixture")
            accumulator.ingest(
                {
                    "choices": [
                        {
                            "delta": {"tool_calls": [tool]},
                            "finish_reason": "length",
                        }
                    ]
                }
            )
            accumulator.complete()
        else:
            convert_response(
                {
                    "choices": [
                        {
                            "message": {"tool_calls": [tool]},
                            "finish_reason": "length",
                        }
                    ]
                },
                requested_model="fixture",
            )
