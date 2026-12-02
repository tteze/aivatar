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
import re
import struct
import urllib.parse
from dataclasses import dataclass
from typing import AsyncIterator, Union

import aiohttp
import msgpack
import numpy as np
import websockets

from . import config

log = logging.getLogger(__name__)


@dataclass
class TTSAudio:
    pcm: np.ndarray  # float32 24 kHz


@dataclass
class TTSWord:
    text: str
    start: float  # secondes, dans l'audio de la réponse
    stop: float


TTSEvent = Union[TTSAudio, TTSWord]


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

    async def events(self) -> AsyncIterator[TTSEvent]:
        """Audio + horodatage de chaque mot prononcé (sert à animer la bouche côté navigateur)."""
        assert self.ws is not None
        try:
            async for raw in self.ws:
                msg = msgpack.unpackb(raw)
                if msg.get("type") == "Audio":
                    yield TTSAudio(np.asarray(msg["pcm"], dtype=np.float32))
                elif msg.get("type") == "Text":
                    if msg.get("text"):  # le serveur envoie aussi un Text vide initial
                        yield TTSWord(msg["text"], float(msg["start_s"]), float(msg["stop_s"]))
                elif msg.get("type") == "Error":
                    log.error("Erreur TTS : %s", msg.get("message"))
        except websockets.ConnectionClosed:
            pass

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()
            self.ws = None


class PocketTTSClient:
    """Kyutai Pocket TTS (CPU), via son serveur HTTP `pocket-tts serve` (POST /tts -> WAV en streaming).

    Le texte du LLM est découpé en phrases, synthétisées l'une après l'autre. Pocket TTS ne donne
    pas l'horodatage des mots : on le déduit de la durée de chaque phrase (au prorata des lettres).
    """

    def __init__(self, url: str = config.POCKET_TTS_URL, voice: str = config.POCKET_TTS_VOICE):
        self.url = url.rstrip("/") + "/tts"
        self.voice = voice
        self._buf = ""
        self._n_segments = 0
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._http: aiohttp.ClientSession | None = None

    async def start(self) -> None:
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=60))

    def _flush(self) -> None:
        text = self._buf.strip()
        self._buf = ""
        if re.search(r"\w", text):
            self._n_segments += 1
            self._queue.put_nowait(text)

    async def send_text(self, text: str) -> None:
        self._buf += prepare_text_for_tts(text)
        stripped = self._buf.rstrip()
        if re.search(r"[.!?…:;]$", stripped):
            self._flush()
        elif stripped.endswith(",") and len(stripped) >= (25 if self._n_segments == 0 else 120):
            # Premier segment court : le son démarre plus tôt.
            self._flush()

    async def send_eos(self) -> None:
        self._flush()
        self._queue.put_nowait(None)

    async def events(self) -> AsyncIterator[TTSEvent]:
        assert self._http is not None
        t_audio = 0.0
        while (sentence := await self._queue.get()) is not None:
            form = aiohttp.FormData()
            form.add_field("text", sentence)
            if self.voice:
                form.add_field("voice_url", self.voice)
            n = 0
            async with self._http.post(self.url, data=form) as resp:
                resp.raise_for_status()
                async for pcm in _wav_stream(resp.content):
                    n += len(pcm)
                    yield TTSAudio(pcm)
            duration = n / config.SAMPLE_RATE
            for word in _spread_words(sentence, t_audio, duration):
                yield word
            t_audio += duration

    async def close(self) -> None:
        # Fermer la session interrompt la requête en cours : le serveur arrête la génération.
        if self._http is not None:
            await self._http.close()
            self._http = None


async def _wav_stream(content: aiohttp.StreamReader) -> AsyncIterator[np.ndarray]:
    """Décode un WAV PCM 16 bits mono reçu en streaming -> float32 24 kHz."""
    header = b""
    rate = config.SAMPLE_RATE
    rest = b""
    in_data = False
    async for chunk in content.iter_any():
        if not in_data:
            header += chunk
            i = header.find(b"data")
            if i < 0 or len(header) < i + 8:
                continue
            f = header.find(b"fmt ")
            if f >= 0:
                rate = struct.unpack("<I", header[f + 12 : f + 16])[0]
            chunk = header[i + 8 :]
            in_data = True
        chunk = rest + chunk
        even = len(chunk) // 2 * 2
        rest = chunk[even:]
        if not even:
            continue
        pcm = np.frombuffer(chunk[:even], dtype="<i2").astype(np.float32) / 32768
        if rate != config.SAMPLE_RATE:
            x = np.arange(0, len(pcm), rate / config.SAMPLE_RATE)
            pcm = np.interp(x, np.arange(len(pcm)), pcm).astype(np.float32)
        yield pcm


def _spread_words(sentence: str, t0: float, duration: float) -> list[TTSWord]:
    """Répartit les mots d'une phrase sur sa durée (au prorata du nombre de lettres)."""
    words = sentence.split()
    if not words or duration <= 0:
        return []
    lead, tail = min(0.08, duration * 0.1), min(0.2, duration * 0.15)  # silences de début et de fin
    span = max(0.05, duration - lead - tail)
    weights = [len(re.sub(r"\W", "", w)) + 1 for w in words]
    total = sum(weights)
    out, t = [], t0 + lead
    for w, k in zip(words, weights):
        d = span * k / total
        out.append(TTSWord(w, t, t + d))
        t += d
    return out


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

    async def events(self) -> AsyncIterator[TTSEvent]:
        sr = config.SAMPLE_RATE
        rng = np.random.default_rng(0)
        t_audio = 0.0
        while (word := await self._queue.get()) is not None:
            dur = 0.12 + 0.045 * len(word.strip())
            yield TTSWord(word.strip(), t_audio, t_audio + dur)
            t = np.arange(int(sr * dur)) / sr
            f0 = 170 + 40 * rng.random()
            env = np.sin(np.pi * t / dur) ** 2
            wave = 0.2 * env * np.sin(2 * np.pi * f0 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 5 * t))
            gap = np.zeros(int(sr * 0.06), dtype=np.float32)
            chunk = np.concatenate([wave.astype(np.float32), gap])
            t_audio += len(chunk) / sr
            for i in range(0, len(chunk), config.STT_FRAME):
                yield TTSAudio(chunk[i : i + config.STT_FRAME])
            await asyncio.sleep(0.02)

    async def close(self) -> None:
        await self._queue.put(None)
