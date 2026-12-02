"""Clients LLM en streaming (API OpenAI-compatible de llama.cpp, ou Claude), découpés en mots pour le TTS."""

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
    _resolved_model: str | None = None  # partagé entre sessions

    def __init__(self, url: str = config.LLM_URL, api_key: str = config.LLM_API_KEY):
        self.base = url.rstrip("/")
        self.url = self.base + "/v1/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._session: aiohttp.ClientSession | None = None

    async def _http(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120), headers=self.headers)
        return self._session

    async def _model(self) -> str:
        """Modèle à utiliser : LLM_MODEL, sinon (API distante) un modèle rapide parmi ceux de la clé."""
        if config.LLM_MODEL:
            return config.LLM_MODEL
        if not self.headers:
            return "local"  # llama.cpp sert un seul modèle, le nom est ignoré
        if LLMClient._resolved_model is None:
            http = await self._http()
            async with http.get(self.base + "/v1/models") as resp:
                resp.raise_for_status()
                ids = [m["id"] for m in (await resp.json()).get("data", [])]
            log.info("Modèles disponibles avec cette clé : %s", ", ".join(ids))
            chat = [i for i in ids if not re.search(r"image|imagine|vision|embed|tts|voice|video", i)] or ids
            fast = [i for i in chat if "fast" in i and "non-reasoning" in i] or [i for i in chat if "fast" in i] or chat
            if not fast:
                raise RuntimeError("Aucun modèle disponible : renseigner LLM_MODEL")
            LLMClient._resolved_model = sorted(fast, reverse=True)[0]
            log.info("Modèle choisi : %s (forcer avec LLM_MODEL=...)", LLMClient._resolved_model)
        return LLMClient._resolved_model

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        payload = {
            "model": await self._model(),
            "messages": messages,
            "stream": True,
            "temperature": config.LLM_TEMPERATURE,
            "max_tokens": config.LLM_MAX_TOKENS,
        }
        http = await self._http()
        async with http.post(self.url, json=payload) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"LLM {resp.status} : {(await resp.text())[:300]}")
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


class AnthropicLLMClient:
    """Claude (API Anthropic) via le SDK officiel. Le texte des conversations est envoyé à Anthropic."""

    DEFAULT_MODEL = "claude-opus-5-5"

    def __init__(self, api_key: str = config.LLM_API_KEY):
        from anthropic import AsyncAnthropic  # importé ici : inutile en mode 100 % local

        self.client = AsyncAnthropic(api_key=api_key or None)
        self.model = config.LLM_MODEL or self.DEFAULT_MODEL

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        if not turns or turns[0]["role"] != "user":
            turns.insert(0, {"role": "user", "content": "Bonjour !"})
        async with self.client.messages.stream(
            model=self.model,
            system=system,
            messages=turns,
            # La réflexion (toujours active sur les modèles récents) compte dans max_tokens.
            max_tokens=max(config.LLM_MAX_TOKENS, 4000),
            output_config={"effort": config.LLM_EFFORT},
        ) as stream:
            async for text in stream.text_stream:
                yield text

    async def words(self, messages: list[dict]) -> AsyncIterator[str]:
        async for word in rechunk_to_words(self.stream(messages)):
            yield word

    async def close(self) -> None:
        await self.client.close()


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
