"""Async SSE streaming client for local CPU llama-server (/v1/chat/completions)."""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator, Dict, List, Optional

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


class LLMClientService:
    """Streams completions from llama-server with CPU-tuned sampling & prompt caching."""

    def __init__(
        self,
        settings: Settings,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._settings = settings
        self._base_url = settings.llm_base_url.rstrip("/")
        self._external_client = http_client

    def build_payload(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, object]:
        """Build OpenAI-compatible payload tuned for MostasharQ (Gemma 3 4B) on CPU."""
        resolved_max_tokens = min(
            max_tokens or self._settings.llm_max_tokens,
            2048,
        )
        resolved_temperature = (
            self._settings.llm_temperature if temperature is None else temperature
        )
        is_gemma = "gemma" in self._settings.llm_model_name.lower()
        messages: List[Dict[str, str]] = []
        if not is_gemma and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})

        if history:
            # Keep last 4 turns trimmed to fit comfortably within -c 4096
            for msg in history[-4:]:
                content = str(msg.get("content") or "").strip()
                role = str(msg.get("role") or "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:600]})

        if is_gemma and system_prompt.strip():
            # Fold system instruction into the first user turn to match Gemma 3 fine-tuning format
            first_user_idx = next(
                (idx for idx, m in enumerate(messages) if m["role"] == "user"),
                None,
            )
            if first_user_idx is not None:
                messages[first_user_idx] = {
                    "role": "user",
                    "content": f"{system_prompt.strip()}\n\n{messages[first_user_idx]['content']}",
                }
                messages.append({"role": "user", "content": user_prompt})
            else:
                messages.append(
                    {"role": "user", "content": f"{system_prompt.strip()}\n\n{user_prompt}"}
                )
        else:
            messages.append({"role": "user", "content": user_prompt})
        return {
            "model": self._settings.llm_model_name,
            "messages": messages,
            "max_tokens": resolved_max_tokens,
            "temperature": resolved_temperature,
            "top_p": self._settings.llm_top_p,
            "min_p": self._settings.llm_min_p,
            "repeat_penalty": self._settings.llm_repeat_penalty,
            "repeat_last_n": self._settings.llm_repeat_last_n,
            "stream": True,
            "cache_prompt": True,
        }

    async def stream_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        history: Optional[List[Dict[str, str]]] = None,
        temperature: Optional[float] = None,
    ) -> AsyncIterator[str]:
        """Stream text tokens from llama-server /v1/chat/completions."""
        url = f"{self._base_url}/v1/chat/completions"
        payload = self.build_payload(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
            history=history,
            temperature=temperature,
        )

        if self._external_client is not None:
            async for token in self._stream_with_client(self._external_client, url, payload):
                yield token
            return

        timeout = httpx.Timeout(
            connect=10.0,
            read=self._settings.llm_timeout_seconds,
            write=30.0,
            pool=10.0,
        )
        async with httpx.AsyncClient(timeout=timeout) as client:
            async for token in self._stream_with_client(client, url, payload):
                yield token

    @staticmethod
    async def _stream_with_client(
        client: httpx.AsyncClient,
        url: str,
        payload: Dict[str, object],
    ) -> AsyncIterator[str]:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                stripped = line.strip()
                if not stripped or not stripped.startswith("data:"):
                    continue
                data_str = stripped[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yield str(content)
