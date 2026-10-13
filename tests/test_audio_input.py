"""Verify actual native audio transport, rather than a transcript placeholder."""

import base64
from typing import Any, cast

import pytest
from purrcept_core.models import AudioBlock, AudioBytes, Message, MessageRole, ModelRequest

from purrcept_litellm import LiteLLMBackend

from .helpers import CaptureCompletion, text_response


@pytest.mark.parametrize("caption", [None, "Recording label"])
@pytest.mark.parametrize("mime,format", [("audio/wav", "wav"), ("audio/mpeg", "mp3")])
async def test_audio_uses_native_content_block(mime: str, format: str, caption: str | None) -> None:
    completion = CaptureCompletion(text_response())
    backend = LiteLLMBackend(completion=completion)
    request = ModelRequest(
        (Message(MessageRole.USER, (AudioBlock(AudioBytes(b"audio", mime), alt_text=caption),)),)
    )
    await backend.generate(request, model="audio-model")
    messages = cast(list[dict[str, Any]], completion.calls[0]["messages"])
    assert messages[0]["content"] == [
        *([{"type": "text", "text": caption}] if caption else []),
        {
            "type": "input_audio",
            "cache_control": {"type": "ephemeral"},
            "input_audio": {
                "data": base64.b64encode(b"audio").decode(),
                "format": format,
            },
        },
    ]
