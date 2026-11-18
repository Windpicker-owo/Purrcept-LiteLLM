"""Prove the public compilation boundary in a fresh transport-free process."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import version

import pytest

from purrcept_litellm.compilation import compiler_identity


def test_compiler_identity_is_stable_and_separates_request_kinds() -> None:
    """Capacity anchors distinguish the two compilers and the installed SDK version."""
    generation = compiler_identity("generation")
    assert generation == compiler_identity("generation")
    assert generation != compiler_identity("decision")
    assert f"litellm/{version('litellm')}:" in generation
    assert len(generation.rsplit(":", 1)[-1]) == 64
    with pytest.raises(ValueError, match="compilation kind"):
        compiler_identity("unsupported")


def test_public_compilers_and_identity_do_not_import_transport_or_send_http() -> None:
    script = r"""
import importlib.abc
import sys
import httpx

class NoTransport(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "litellm" or fullname.startswith("litellm."):
            raise AssertionError("Compilation imported the transport SDK")

def forbidden(*args, **kwargs):
    raise AssertionError("Compilation attempted HTTP")

httpx.Client.send = forbidden
httpx.AsyncClient.send = forbidden
sys.meta_path.insert(0, NoTransport())

from purrcept_core.models import (
    ModelRequest, ModelSettings, Message, DecisionRequest, PredicateQuestion,
)
from purrcept_litellm.compilation import compile_request, compile_decision, compiler_identity
from purrcept_litellm import LiteLLMConfig, LiteLLMDecisionConfig

generation = ModelRequest(
    (Message.user("Local material"),), settings=ModelSettings(max_output_tokens=64)
)
payload = compile_request(generation, model="openai/synthetic", config=LiteLLMConfig())
assert payload["messages"][0]["content"]
decision = DecisionRequest("Local material", (PredicateQuestion("check", "Is this local?"),))
compiled = compile_decision(decision, model="typesafe/synthetic", config=LiteLLMDecisionConfig())
assert compiled["input"]
first = compiler_identity("generation")
assert first == compiler_identity("generation")
assert first != compiler_identity("decision")
assert len(first.rsplit(":", 1)[-1]) == 64
try:
    compiler_identity("unsupported")
except ValueError:
    pass
else:
    raise AssertionError("Unknown compilation kind was accepted")
assert "litellm" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=30, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
