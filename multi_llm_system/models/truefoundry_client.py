"""Unified TrueFoundry client — all models via one OpenAI-compatible gateway."""

from __future__ import annotations

import asyncio

import httpx

from multi_llm_system.utils import ModelConfig, ModelResponse, Timer, logger

from .base import BaseLLMClient


class TrueFoundryClient(BaseLLMClient):
    """Async client for TrueFoundry's OpenAI-compatible chat completions API."""

    def __init__(self, api_key: str, base_url: str, config: ModelConfig) -> None:
        super().__init__(api_key, config)
        self._base_url = base_url
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    async def generate(self, prompt: str, system_prompt: str = "") -> ModelResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.config.model_id.value,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 2):
            timer = Timer()
            try:
                with timer:
                    resp = await self._http.post(self._base_url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()

                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {})
                logger.info(
                    "TrueFoundry [%s] responded in %.0f ms (attempt %d)",
                    self.config.display_name,
                    timer.elapsed_ms,
                    attempt,
                )
                return ModelResponse(
                    model_id=self.config.model_id.value,
                    response_text=text,
                    latency_ms=timer.elapsed_ms,
                    token_count=usage.get("total_tokens"),
                )

            except (httpx.HTTPStatusError, httpx.RequestError, KeyError, IndexError) as exc:
                last_error = exc
                logger.warning(
                    "TrueFoundry [%s] attempt %d/%d failed: %s",
                    self.config.display_name,
                    attempt,
                    self.config.max_retries + 1,
                    exc,
                )
                if attempt <= self.config.max_retries:
                    await asyncio.sleep(2 ** attempt)

        return ModelResponse(
            model_id=self.config.model_id.value,
            response_text="",
            latency_ms=0,
            error=f"All {self.config.max_retries + 1} attempts failed: {last_error}",
        )

    async def close(self) -> None:
        await self._http.aclose()
