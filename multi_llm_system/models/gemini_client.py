"""Google Gemini client with retry and timeout handling."""

from __future__ import annotations

import asyncio

import httpx

from multi_llm_system.utils import ModelConfig, ModelResponse, Timer, logger

from .base import BaseLLMClient


class GeminiClient(BaseLLMClient):
    """Async client for the Google Gemini generateContent API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, config: ModelConfig) -> None:
        super().__init__(api_key, config)
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds, connect=10.0),
            headers={"Content-Type": "application/json"},
        )

    def _endpoint(self) -> str:
        return (
            f"{self.BASE_URL}/{self.config.model_id.value}"
            f":generateContent?key={self.api_key}"
        )

    async def generate(self, prompt: str, system_prompt: str = "") -> ModelResponse:
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
            },
        }

        last_error: Exception | None = None
        for attempt in range(1, self.config.max_retries + 2):
            timer = Timer()
            try:
                with timer:
                    resp = await self._http.post(self._endpoint(), json=payload)
                    resp.raise_for_status()
                    data = resp.json()

                candidates = data.get("candidates", [])
                if not candidates:
                    raise ValueError("Gemini returned no candidates")

                parts = candidates[0].get("content", {}).get("parts", [])
                text = "\n".join(p.get("text", "") for p in parts)
                usage = data.get("usageMetadata", {})
                total_tokens = usage.get("totalTokenCount")

                logger.info(
                    "Gemini [%s] responded in %.0f ms (attempt %d)",
                    self.config.model_id.value,
                    timer.elapsed_ms,
                    attempt,
                )
                return ModelResponse(
                    model_id=self.config.model_id.value,
                    response_text=text,
                    latency_ms=timer.elapsed_ms,
                    token_count=total_tokens,
                )

            except (
                httpx.HTTPStatusError,
                httpx.RequestError,
                KeyError,
                ValueError,
            ) as exc:
                last_error = exc
                logger.warning(
                    "Gemini attempt %d/%d failed: %s",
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
