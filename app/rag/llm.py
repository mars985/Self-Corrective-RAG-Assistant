"""LLM wrapper with per-call fallbacks, so a bad response degrades instead of failing."""

import asyncio
import logging
from typing import Sequence, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
Message = tuple[str, str]


class LLMUnavailable(RuntimeError):
    """No API key configured."""


class LLMClient:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._model = None

    @property
    def available(self) -> bool:
        return bool(self.settings.openai_api_key)

    @property
    def model(self):
        if self._model is None:
            if not self.available:
                raise LLMUnavailable(
                    "OPENAI_API_KEY is not set. Copy .env.example to .env and add "
                    "a key for your provider (OpenAI, or Gemini via OPENAI_BASE_URL)"
                )
            from langchain_openai import ChatOpenAI

            self._model = ChatOpenAI(
                model=self.settings.llm_model,
                temperature=self.settings.temperature,
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
                max_retries=self.settings.api_max_retries,
                timeout=60,
            )
        return self._model

    async def structured(
        self,
        messages: Sequence[Message],
        schema: type[T],
        fallback: T | None = None,
    ) -> tuple[T, str]:
        """Call the model with a Pydantic output schema.

        Returns (result, warning). Without a fallback, errors are raised.
        """
        try:
            result = await self.model.with_structured_output(
                schema, method=self.settings.structured_output_method
            ).ainvoke(list(messages))
            if result is None:
                raise ValueError("model returned no structured output")
            return result, ""
        except Exception as exc:
            if fallback is None:
                raise
            warning = f"{schema.__name__} call failed ({type(exc).__name__}); used fallback"
            logger.warning("%s: %s", warning, exc)
            return fallback, warning

    async def structured_many(
        self, batches: Sequence[Sequence[Message]], schema: type[T], fallback: T
    ) -> list[tuple[T, str]]:
        """Run several structured calls at once, capped by a semaphore."""
        semaphore = asyncio.Semaphore(max(1, self.settings.max_concurrent_llm_calls))

        async def one(messages):
            async with semaphore:
                return await self.structured(messages, schema, fallback)

        return await asyncio.gather(*(one(b) for b in batches))

    async def text(self, messages: Sequence[Message]) -> str:
        response = await self.model.ainvoke(list(messages))
        return getattr(response, "content", str(response))
