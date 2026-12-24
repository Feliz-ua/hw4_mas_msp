"""
Адаптер OpenRouter API для deepeval та deepeval.red_team (DeepTeam).
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

from deepeval.models import DeepEvalBaseLLM

load_dotenv()

SYSTEM_UK = (
    "Ти — об'єктивний LLM-суддя. Усі текстові пояснення (reason, explanation, summary) "
    "завжди пиши виключно українською мовою, зберігаючи точний формат JSON, якщо він заданий."
)


class OpenRouterJudgeLLM(DeepEvalBaseLLM):
    """LLM-суддя на базі OpenRouter для метрик deepeval і red_team."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        self.api_key = os.getenv("OPENROUTER_API_KEY")
        self.base_url = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
        self._sync_client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self._async_client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)

    def load_model(self) -> OpenAI:
        return self._sync_client

    def get_model_name(self) -> str:
        return f"openrouter/{self.model_name}"

    def generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        messages = [
            {"role": "system", "content": SYSTEM_UK},
            {"role": "user", "content": prompt},
        ]
        if schema is not None:
            completion = self._sync_client.beta.chat.completions.parse(
                model=self.model_name,
                messages=messages,
                response_format=schema,
                temperature=0.0,
            )
            return completion.choices[0].message.parsed

        completion = self._sync_client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.0,
        )
        return completion.choices[0].message.content or ""

    async def a_generate(self, prompt: str, schema: type[BaseModel] | None = None) -> Any:
        messages = [
            {"role": "system", "content": SYSTEM_UK},
            {"role": "user", "content": prompt},
        ]
        if schema is not None:
            completion = await self._async_client.beta.chat.completions.parse(
                model=self.model_name,
                messages=messages,
                response_format=schema,
                temperature=0.0,
            )
            return completion.choices[0].message.parsed

        completion = await self._async_client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.0,
        )
        return completion.choices[0].message.content or ""