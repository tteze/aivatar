"""Client LLM (API OpenAI-compatible de llama.cpp) en streaming, découpé en mots pour le TTS."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import AsyncIterator

import aiohttp

from . import config

log = logging.getLogger(__name__)


async def rechunk_to_words(deltas: AsyncIterator[str]) -> AsyncIterator[str]:
    """Regroupe les tokens en mots entiers (« Bonjour », « à », « tous »...), espace en tête.

    Le TTS prononce mal les mots coupés en plusieurs morceaux.
    """
    buffer = ""
    async for delta in deltas:
        buffer += delta
        # Un mot est complet quand un espace le suit.
        while (m := re.search(r"\S\s", buffer)) is not None:
            end = m.start() + 1
            word, buffer = buffer[:end], buffer[end:]
            word = re.sub(r"\s+", " ", word)
            if word.strip():
                yield word
    if buffer.strip():
        yield re.sub(r"\s+", " ", buffer).rstrip()


class LLMClient:
    def __init__(self, url: str = config.LLM_URL):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self._session: aiohttp.ClientSession | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120))
        return self._session

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        payload = {
            "model": config.LLM_MODEL,
            "messages": messages,
            "stream": True,
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": config.LLM_MAX_TOKENS,
        }
        http = await self._http()
        async with http.post(self.url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if choices:
                    delta = choices[0].get("delta", {}).get("content")
                    if delta:
                        yield delta

    async def words(self, messages: list[dict]) -> AsyncIterator[str]:
        async for word in rechunk_to_words(self.stream(messages)):
            yield word

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()


class MockLLM:
    """LLM factice : répond par une phrase fixe, en streaming."""

    async def words(self, messages: list[dict]) -> AsyncIterator[str]:
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if len(messages) <= 2:
            text = "Bonjour, je suis Léa, l'avatar de démonstration. Comment puis-je vous aider ?"
        else:
            text = f"Vous avez dit : {last.strip()}. C'est noté, et ceci est une réponse de test."
        await asyncio.sleep(0.3)
        for word in re.findall(r"\s*\S+", text):
            await asyncio.sleep(0.05)
            yield word

    async def close(self) -> None:
        pass
