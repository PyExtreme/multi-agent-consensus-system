"""Anthropic Claude client with retry and timeout handling."""

from __future__ import annotations

import asyncio

import httpx

from multi_llm_system.utils import ModelConfig, ModelResponse, Timer, logger

from .base import BaseLLMClient


class ClaudeClient(BaseLLMClient):
    """Async client for the Anthropic Messages API."""

    BASE_URL = "https://api.anthropic.com/v1/messages"

    def __init__(self, api_key: str, config: ModelConfig) -> None:
        super().__init__(api_key, config)
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )

    async def generate(self, prompt: str, system_prompt: str = "") -> ModelResponse:
        payload: dict = {
            "model": self.config.model_id.value,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 2):
            timer = Timer()
            try:
                with timer:
                    resp = await self._http.post(self.BASE_URL, json=payload)
                    resp.raise_for_status()
                    data = resp.json()

                text_blocks = [
                    block["text"]
                    for block in data.get("content", [])
                    if block.get("type") == "text"
                ]
                text = "\n".join(text_blocks)
                usage = data.get("usage", {})
                total_tokens = (
                    usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
                )

                logger.info(
                    "Claude [%s] responded in %.0f ms (attempt %d)",
                    self.config.model_id.value,
                    timer.elapsed_ms,
                    attempt,
                )
                return ModelResponse(
                    model_id=self.config.model_id.value,
                    response_text=text,
                    latency_ms=timer.elapsed_ms,
                    token_count=total_tokens if total_tokens else None,
                )

            except (httpx.HTTPStatusError, httpx.RequestError, KeyError) as exc:
                last_error = exc
                logger.warning(
                    "Claude [%s] attempt %d/%d failed: %s",
                    self.config.model_id.value,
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
