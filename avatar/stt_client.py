"""Client streaming pour Kyutai STT (moshi-server, /api/asr-streaming).

Protocole (msgpack sur WebSocket), repris de kyutai-labs/unmute :
  -> {"type": "Audio", "pcm": [float32 24 kHz]}   (trames de 80 ms)
  <- {"type": "Ready"}
  <- {"type": "Word", "text": str, "start_time": float}
  <- {"type": "EndWord", "stop_time": float}
  <- {"type": "Step", "step_idx": int, "prs": [float, ...]}  # prs[2] = probabilité de pause
"""

from __future__ import annotations

import asyncio
import logging
from typing import AsyncIterator

import msgpack
import numpy as np
import websockets

from . import config

log = logging.getLogger(__name__)

FRAME_TIME_SEC = config.STT_FRAME / config.SAMPLE_RATE  # 0.08
STT_DELAY_SEC = 0.5  # délai du modèle stt-1b-en_fr


class STTClient:
    """Une connexion = une session utilisateur. Expose la prédiction de pause (VAD sémantique)."""

    delay_sec = STT_DELAY_SEC

    def __init__(self, url: str = config.STT_URL):
        self.url = url.rstrip("/") + "/api/asr-streaming"
        self.ws: websockets.WebSocketClientProtocol | None = None
        # Temps "modèle" (en s) correspondant au dernier Step reçu.
        self.current_time = -STT_DELAY_SEC
        # Probabilité que l'utilisateur ait fini de parler (0 = parle, 1 = pause).
        self.pause_prediction = 1.0
        self._steps_to_ignore = 12  # la prédiction est instable au tout début

    async def start(self) -> None:
        log.info("Connexion STT %s", self.url)
        self.ws = await websockets.connect(
            self.url,
            extra_headers={"kyutai-api-key": config.KYUTAI_API_KEY},
            max_size=None,
        )
        msg = msgpack.unpackb(await self.ws.recv())
        if msg.get("type") != "Ready":
            await self.ws.close()
            raise RuntimeError(f"STT indisponible : {msg}")
        log.info("STT prêt")

    async def send_audio(self, pcm: np.ndarray) -> None:
        if self.ws is None:
            return
        data = {"type": "Audio", "pcm": pcm.astype(np.float32).tolist()}
        await self.ws.send(msgpack.packb(data, use_bin_type=True, use_single_float=True))

    async def words(self) -> AsyncIterator[str]:
        """Itère sur les mots transcrits ; met à jour `current_time` et `pause_prediction`."""
        assert self.ws is not None
        try:
            async for raw in self.ws:
                msg = msgpack.unpackb(raw)
                kind = msg.get("type")
                if kind == "Word":
                    yield msg["text"]
                elif kind == "Step":
                    self.current_time += FRAME_TIME_SEC
                    if self._steps_to_ignore > 0:
                        self._steps_to_ignore -= 1
                    else:
                        self.pause_prediction = float(msg["prs"][2])
                elif kind == "Error":
                    log.error("Erreur STT : %s", msg.get("message"))
        except websockets.ConnectionClosed:
            log.info("Connexion STT fermée")

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()
            self.ws = None


class MockSTT:
    """STT factice : ne transcrit rien (utiliser la saisie texte de l'interface)."""

    delay_sec = 0.0

    def __init__(self):
        self.current_time = 0.0
        self.pause_prediction = 1.0
        self._closed = asyncio.Event()

    async def start(self) -> None:
        pass

    async def send_audio(self, pcm: np.ndarray) -> None:
        self.current_time += len(pcm) / config.SAMPLE_RATE

    async def words(self) -> AsyncIterator[str]:
        await self._closed.wait()
        return
        yield  # pragma: no cover

    async def close(self) -> None:
        self._closed.set()
