"""OpenAI provider: request shape, response mapping and streaming, with a fake client."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core.errors import LLMUnavailableError
from app.generation.providers.openai_provider import OpenAIProvider


def _ns(**kwargs) -> SimpleNamespace:
    return SimpleNamespace(**kwargs)


class _FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        async def gen():
            for c in self._chunks:
                yield c

        return gen()


class _FakeCompletions:
    def __init__(self, result):
        self.result = result
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def _provider(model: str, result) -> tuple[OpenAIProvider, _FakeCompletions]:
    p = OpenAIProvider(model=model, api_key="sk-test")
    completions = _FakeCompletions(result)
    p._client = _ns(chat=_ns(completions=completions))
    return p, completions


def _completion(text: str):
    return _ns(
        model="gpt-4.1-mini",
        choices=[_ns(message=_ns(content=text, refusal=None), finish_reason="stop")],
        usage=_ns(prompt_tokens=11, completion_tokens=7),
    )


async def test_generate_maps_text_and_usage():
    p, calls = _provider("gpt-4.1-mini", _completion("  नमस्ते  "))
    r = await p.generate("sys", "user", max_tokens=50, temperature=0.1)

    assert (r.text, r.input_tokens, r.output_tokens) == ("नमस्ते", 11, 7)
    sent = calls.calls[0]
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["max_completion_tokens"] == 50
    assert sent["temperature"] == 0.1


async def test_reasoning_models_get_no_temperature():
    p, calls = _provider("gpt-5-mini", _completion("ok"))
    await p.generate("s", "u", temperature=0.2)
    assert "temperature" not in calls.calls[0]


async def test_api_errors_surface_as_llm_unavailable():
    p, _ = _provider("gpt-4.1-mini", RuntimeError("429 rate limited"))
    with pytest.raises(LLMUnavailableError):
        await p.generate("s", "u")


async def test_stream_yields_text_then_usage():
    chunks = [
        _ns(usage=None, choices=[_ns(delta=_ns(content="Hel"), finish_reason=None)]),
        _ns(usage=None, choices=[_ns(delta=_ns(content="lo"), finish_reason="stop")]),
        _ns(usage=_ns(prompt_tokens=5, completion_tokens=2), choices=[]),
    ]
    p, calls = _provider("gpt-4.1-mini", _FakeStream(chunks))
    out = [c async for c in p.stream("s", "u")]

    assert "".join(c.text for c in out) == "Hello"
    assert out[-1].done and out[-1].usage.output_tokens == 2
    assert calls.calls[0]["stream_options"] == {"include_usage": True}


def test_missing_key_is_rejected(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "openai_api_key", None)
    with pytest.raises(LLMUnavailableError):
        OpenAIProvider(model="gpt-4.1-mini")
