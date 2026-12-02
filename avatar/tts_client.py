"""Client streaming pour Kyutai TTS (moshi-server, /api/tts_streaming).

Le TTS consomme le texte mot à mot pendant que le LLM génère, et renvoie l'audio au fil de l'eau.
Protocole (msgpack), repris de kyutai-labs/unmute :
  -> {"type": "Text", "text": " mot"}  ...  {"type": "Eos"}
  <- {"type": "Ready"}
  <- {"type": "Audio", "pcm": [float32 24 kHz]}
  <- {"type": "Text", "text": str, "start_s": float, "stop_s": float}
"""

from __future__ import annotations

import asyncio
import logging
import urllib.parse
from typing import AsyncIterator

import msgpack
import numpy as np
import websockets

from . import config

log = logging.getLogger(__name__)


def prepare_text_for_tts(text: str) -> str:
    for char in "*_`#":
        text = text.replace(char, "")
    return (
        text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        .replace(" : ", " ")
    )


class TTSClient:
    """Une connexion par réponse de l'avatar."""

    def __init__(self, url: str = config.TTS_URL, voice: str = config.TTS_VOICE):
        params = {"voice": voice, "cfg_alpha": "1.5", "format": "PcmMessagePack"}
        self.url = url.rstrip("/") + "/api/tts_streaming?" + urllib.parse.urlencode(params)
        self.ws: websockets.WebSocketClientProtocol | None = None

    async def start(self) -> None:
        for attempt in range(20):
            self.ws = await websockets.connect(
                self.url,
                extra_headers={"kyutai-api-key": config.KYUTAI_API_KEY},
                max_size=None,
            )
            # Le serveur peut renvoyer des paquets d'un client précédent avant le Ready.
            for _ in range(10):
                msg = msgpack.unpackb(await self.ws.recv())
                if msg.get("type") == "Ready":
                    return
                if msg.get("type") == "Error":
                    break  # serveur saturé (connexion précédente pas encore libérée)
            await self.ws.close()
            await asyncio.sleep(min(0.05 * 1.5**attempt, 1.0))
        raise RuntimeError("TTS indisponible")

    async def send_text(self, text: str) -> None:
        text = prepare_text_for_tts(text)
        if self.ws is not None and text.strip():
            await self.ws.send(msgpack.packb({"type": "Text", "text": text}))

    async def send_eos(self) -> None:
        if self.ws is not None:
            await self.ws.send(msgpack.packb({"type": "Eos"}))

    async def audio(self) -> AsyncIterator[np.ndarray]:
        assert self.ws is not None
        try:
            async for raw in self.ws:
                msg = msgpack.unpackb(raw)
                if msg.get("type") == "Audio":
                    yield np.asarray(msg["pcm"], dtype=np.float32)
                elif msg.get("type") == "Error":
                    log.error("Erreur TTS : %s", msg.get("message"))
        except websockets.ConnectionClosed:
            pass

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()
            self.ws = None


class MockTTS:
    """TTS factice : une « syllabe » (bip modulé) par mot, ~4 mots/s, plus rapide que le temps réel."""

    def __init__(self):
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def start(self) -> None:
        pass

    async def send_text(self, text: str) -> None:
        await self._queue.put(text)

    async def send_eos(self) -> None:
        await self._queue.put(None)

    async def audio(self) -> AsyncIterator[np.ndarray]:
        sr = config.SAMPLE_RATE
        rng = np.random.default_rng(0)
        while (word := await self._queue.get()) is not None:
            dur = 0.12 + 0.045 * len(word.strip())
            t = np.arange(int(sr * dur)) / sr
            f0 = 170 + 40 * rng.random()
            env = np.sin(np.pi * t / dur) ** 2
            wave = 0.2 * env * np.sin(2 * np.pi * f0 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 5 * t))
            gap = np.zeros(int(sr * 0.06), dtype=np.float32)
            chunk = np.concatenate([wave.astype(np.float32), gap])
            for i in range(0, len(chunk), config.STT_FRAME):
                yield chunk[i : i + config.STT_FRAME]
            await asyncio.sleep(0.02)

    async def close(self) -> None:
        await self._queue.put(None)
