"""Async OpenAI-compatible LLM client (works natively with Ollama, LM Studio, vLLM)."""

from __future__ import annotations

import json
import re
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from learnllm.config import LLMConfig

T = TypeVar("T", bound=BaseModel)


class LLMConnectionStatus(BaseModel):
    ok: bool
    provider: str
    base_url: str
    configured_model: str
    available_models: list[str] = []
    detail: str = ""


def _extract_json_block(raw: str) -> str:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    # Find outermost JSON object or array
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [i for i in (start_obj, start_arr) if i != -1]
    if not starts:
        return text
    start = min(starts)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = text.rfind(close_ch)
    if end != -1 and end > start:
        return text[start : end + 1]
    return text


class LLMClient:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    async def check_connection(self) -> LLMConnectionStatus:
        base = self.config.base_url.rstrip("/")
        models_url = f"{base}/models"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(models_url, headers=self._headers())
                resp.raise_for_status()
                payload = resp.json()
            models = [m.get("id", "") for m in payload.get("data", []) if isinstance(m, dict) and m.get("id")]
            return LLMConnectionStatus(
                ok=True,
                provider=self.config.provider,
                base_url=self.config.base_url,
                configured_model=self.config.model,
                available_models=models,
                detail=f"Connected ({len(models)} model(s) available)",
            )
        except Exception as exc:
            return LLMConnectionStatus(
                ok=False,
                provider=self.config.provider,
                base_url=self.config.base_url,
                configured_model=self.config.model,
                detail=f"Not reachable ({exc.__class__.__name__}: {exc})",
            )

    async def generate_text(
        self,
        system: str,
        user: str,
        temperature: float = 0.4,
        json_mode: bool = False,
    ) -> str:
        url = f"{self.config.base_url.rstrip('/')}/chat/completions"
        payload: dict = {
            "model": self.config.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=float(self.config.timeout_seconds)) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
            if resp.status_code >= 400 and json_mode:
                # Some local servers reject response_format; retry without it
                payload.pop("response_format", None)
                resp = await client.post(url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            data = resp.json()

        return data["choices"][0]["message"]["content"]

    async def generate_json(
        self,
        system: str,
        user: str,
        schema: type[T],
        temperature: float = 0.35,
        retries: int = 2,
    ) -> T:
        schema_json = json.dumps(schema.model_json_schema(), indent=2)
        full_system = (
            f"{system}\n\n"
            "Return ONLY valid JSON matching this JSON Schema (no commentary, no markdown wrapper):\n"
            f"{schema_json}"
        )

        last_err: Exception | None = None
        prompt = user
        for attempt in range(retries + 1):
            raw = await self.generate_text(
                system=full_system,
                user=prompt,
                temperature=temperature if attempt == 0 else 0.1,
                json_mode=True,
            )
            cleaned = _extract_json_block(raw)
            try:
                parsed = json.loads(cleaned)
                return schema.model_validate(parsed)
            except (json.JSONDecodeError, ValidationError) as exc:
                last_err = exc
                prompt = (
                    f"{user}\n\n"
                    f"Your previous JSON response failed validation:\n{exc}\n"
                    "Fix the JSON strictly to match the schema and output ONLY valid JSON."
                )

        raise RuntimeError(f"LLM failed to produce valid {schema.__name__} JSON after {retries + 1} attempts: {last_err}")
