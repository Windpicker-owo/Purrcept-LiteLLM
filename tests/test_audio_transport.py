"""Check audio role placement through the real SDK and a local HTTP substitute.

The generated WAV is deliberately large enough that treating its base64 as text
would dominate a prompt. No model or device is contacted; the loopback endpoint
checks the actual wire request, not just the Core request or compiler output.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import wave
from typing import cast

from purrcept_core.models import (
    AudioBlock,
    AudioBytes,
    CacheMode,
    Message,
    MessageRole,
    ModelRequest,
    PromptCachePolicy,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)

from purrcept_litellm import LiteLLMBackend


async def test_tool_audio_reaches_http_as_user_audio_without_textual_base64() -> None:
    """A compatible gateway receives text-only tool replies and exactly one native audio part."""
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(bytes(8000 * 2 * 217))
    audio = output.getvalue()
    received: list[dict[str, object]] = []

    async def respond(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode()
            length = next(
                int(line.split(":", 1)[1])
                for line in headers.splitlines()
                if line.lower().startswith("content-length:")
            )
            received.append(json.loads(await reader.readexactly(length)))
            chunk = {
                "id": "local-audio",
                "model": "synthetic",
                "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
            }
            body = ("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(respond, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        backend = LiteLLMBackend(api_key="synthetic", api_base=f"http://127.0.0.1:{port}/v1")
        request = ModelRequest(
            (
                Message(
                    MessageRole.ASSISTANT,
                    (ToolCallBlock("audio-call", "listen"), ToolCallBlock("other-call", "read")),
                ),
                Message(
                    MessageRole.TOOL,
                    (
                        ToolResultBlock(
                            "audio-call",
                            content=(
                                TextBlock("loaded"),
                                AudioBlock(AudioBytes(audio, "audio/wav")),
                            ),
                        ),
                    ),
                ),
                Message(
                    MessageRole.TOOL, (ToolResultBlock("other-call", content=(TextBlock("done"),)),)
                ),
            ),
            cache=PromptCachePolicy(mode=CacheMode.DISABLED),
        )
        response = await backend.generate(request, model="openai/gemini-4-argon-high")
        assert response.text == "ok"

    assert len(received) == 1
    raw_messages = received[0]["messages"]
    assert isinstance(raw_messages, list)
    messages = cast(list[dict[str, object]], raw_messages)
    assert [message["role"] for message in messages] == ["assistant", "tool", "tool", "user"]
    assert messages[1]["content"] == "loaded" and messages[2]["content"] == "done"
    assert messages[3]["content"] == [
        {"type": "text", "text": "Media attachments from tool result audio-call:"},
        {
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"},
        },
    ]
