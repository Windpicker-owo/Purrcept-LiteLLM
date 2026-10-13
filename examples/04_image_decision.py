"""Evaluate a local product image using OpenAI Decisions and OPENAI_API_KEY.

File loading belongs to the application; the model receives immutable encoded
bytes. Refusal is printed as a typed result rather than treated as no damage.
"""

import argparse
import asyncio
from pathlib import Path

from purrcept_core import AgentDriver, AgentFlow, InlineExecutor, perform
from purrcept_core.models import (
    DecisionModel,
    DecisionRequest,
    DecisionResponse,
    ImageBlock,
    ImageBytes,
    PredicateQuestion,
    TextBlock,
)

from purrcept_litellm import LiteLLMDecisionBackend


def inspect_product(model: DecisionModel, image: ImageBytes) -> AgentFlow[DecisionResponse]:
    """Keep image evidence visible to the provider rather than substituting a description."""
    request = DecisionRequest(
        (TextBlock("Inspect this product."), ImageBlock(image)),
        (PredicateQuestion("damaged", "Is there a visible crack, tear, or dent? Ignore shadows."),),
    )
    return (yield from perform(model.decide(request)))


async def main(image: ImageBytes) -> None:
    """Use the standard driver without a chat conversation or token stream."""
    model = DecisionModel(LiteLLMDecisionBackend(timeout=30), "openai/gpt-6-luna")
    result = await AgentDriver(InlineExecutor()).run(inspect_product(model, image), host=None)
    print(result.answer("damaged"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    path = Path(parser.parse_args().image)
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    if path.suffix.lower() not in media_types:
        parser.error("Use a PNG, JPEG, WebP, or GIF file.")
    asyncio.run(main(ImageBytes(path.read_bytes(), media_types[path.suffix.lower()])))
