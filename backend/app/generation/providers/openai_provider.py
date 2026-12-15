"""OpenAI provider.

Switching to it is a `.env` change (`LLM__PROVIDER=openai` plus
`OPENAI_API_KEY`), like the other vendors (§8.3, NFR-9). Uses the Chat
Completions API, which every current OpenAI chat model supports. Setting
`OPENAI_BASE_URL` also points it at any OpenAI-compatible server.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.core.config import settings
from app.core.errors import LLMUnavailableError
from app.core.logging import get_logger
from app.generation.providers.base import LLMProvider, LLMResponse, StreamChunk

log = get_logger(__name__)

# Reasoning models (o-series, gpt-5 family) reject a non-default temperature.
_FIXED_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def _supports_temperature(model: str) -> bool:
    return not model.lower().startswith(_FIXED_TEMPERATURE_PREFIXES)


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or settings.llm.resolved_model
        self._api_key = api_key or settings.openai_api_key
        self._client = None

        if not self._api_key:
            raise LLMUnavailableError("OPENAI_API_KEY is not set.")

    def _get_client(self):
        if self._client is None:
            import openai

            self._client = openai.AsyncOpenAI(
                api_key=self._api_key,
                timeout=settings.llm.timeout_seconds,
                max_retries=settings.llm.max_retries,
            )
        return self._client

    def _request_kwargs(
        self, system: str, user: str, max_tokens: int | None, temperature: float | None
    ) -> dict:
        kwargs: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # `max_tokens` is rejected by reasoning models; this works for all.
            "max_completion_tokens": max_tokens or settings.llm.max_tokens,
        }
        if _supports_temperature(self.model):
            kwargs["temperature"] = settings.llm.temperature if temperature is None else temperature
        return kwargs

    async def generate(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        client = self._get_client()
        try:
            completion = await client.chat.completions.create(
                **self._request_kwargs(system, user, max_tokens, temperature)
            )
        except Exception as exc:
            raise LLMUnavailableError(f"OpenAI request failed: {str(exc)[:200]}") from exc

        choice = completion.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMUnavailableError("The model declined to answer this request.")

        usage = completion.usage
        return LLMResponse(
            text=(choice.message.content or "").strip(),
            model=completion.model or self.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            finish_reason=choice.finish_reason,
        )

    async def stream(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> AsyncIterator[StreamChunk]:
        client = self._get_client()
        input_tokens = output_tokens = 0
        finish_reason: str | None = None
        try:
            stream = await client.chat.completions.create(
                **self._request_kwargs(system, user, max_tokens, temperature),
                stream=True,
                stream_options={"include_usage": True},
            )
            async for chunk in stream:
                # The final chunk carries usage and has no choices.
                if chunk.usage:
                    input_tokens = chunk.usage.prompt_tokens
                    output_tokens = chunk.usage.completion_tokens
                for choice in chunk.choices:
                    if choice.finish_reason:
                        finish_reason = choice.finish_reason
                    if choice.delta and choice.delta.content:
                        yield StreamChunk(text=choice.delta.content)
        except Exception as exc:
            raise LLMUnavailableError(f"OpenAI stream failed: {str(exc)[:200]}") from exc

        yield StreamChunk(
            text="",
            done=True,
            usage=LLMResponse(
                text="",
                model=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                finish_reason=finish_reason,
            ),
        )
