"""Flux audio de l'avatar vers le navigateur, cadencé en temps réel.

Le personnage est animé côté navigateur (VRM / three.js) : le serveur n'envoie que l'audio, plus
les horodatages des mots (événements JSON « word »). L'horloge émet un paquet toutes les 40 ms
(960 échantillons, silence au repos). Chaque paquet indique le tour de parole et la position
dans l'audio de ce tour : le navigateur sait ainsi à quel instant chaque mot est prononcé.

Format binaire d'un paquet (little-endian) :
  u8 type=2 | u8 flags (bit0 = parle) | u16 0 | u32 tour | u32 position (échantillons) | audio int16
"""

from __future__ import annotations

import asyncio
import collections
import logging
import struct
from dataclasses import dataclass
from typing import Awaitable, Callable

import numpy as np

from . import config

log = logging.getLogger(__name__)

SPF = config.SAMPLES_PER_PACKET
SILENCE = bytes(SPF * 2)
HEADER = struct.Struct("<BBHII")


@dataclass
class AudioItem:
    pcm: bytes  # int16, 960 échantillons
    turn: int
    offset: int  # position du premier échantillon dans l'audio du tour


@dataclass
class EndOfSpeech:
    turn: int


class AudioClock:
    def __init__(
        self,
        send: Callable[[bytes], Awaitable[None]],
        on_speech_start: Callable[[], None],
        on_speech_end: Callable[[int], None],
    ):
        self.send = send
        self.on_speech_start = on_speech_start
        self.on_speech_end = on_speech_end
        self.items: collections.deque[AudioItem | EndOfSpeech] = collections.deque()
        self.talking = False
        self.underruns = 0

    def push(self, item: AudioItem | EndOfSpeech) -> None:
        self.items.append(item)

    def clear(self) -> None:
        self.items.clear()
        self.talking = False

    def _next(self) -> tuple[bytes, int, int, bool]:
        if not self.talking and self.items:
            # Petit tampon avant de démarrer, pour absorber les irrégularités du TTS.
            if len(self.items) >= config.PREBUFFER_PACKETS or any(isinstance(i, EndOfSpeech) for i in self.items):
                self.talking = True
                self.on_speech_start()
        while self.talking and self.items:
            item = self.items.popleft()
            if isinstance(item, EndOfSpeech):
                self.talking = False
                self.on_speech_end(item.turn)
                break
            return item.pcm, item.turn, item.offset, True
        if self.talking:
            self.underruns += 1  # le TTS n'a pas suivi : silence
        return SILENCE, 0, 0, False

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        period = SPF / config.SAMPLE_RATE
        t0 = loop.time()
        n = 0
        while True:
            n += 1
            delay = t0 + n * period - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.5:
                log.warning("Horloge audio en retard de %.0f ms, resynchronisation", -delay * 1000)
                t0 = loop.time() - n * period
            pcm, turn, offset, talking = self._next()
            await self.send(HEADER.pack(2, int(talking), 0, turn, offset) + pcm)


class SpeechStreamer:
    """Audio TTS (float32 24 kHz, morceaux de taille quelconque) -> paquets de 40 ms dans l'horloge."""

    def __init__(self, clock: AudioClock, turn: int):
        self.clock = clock
        self.turn = turn
        self._pending = np.zeros(0, np.float32)
        self._offset = 0

    def _push(self, chunk: np.ndarray) -> None:
        pcm = np.zeros(SPF, np.int16)
        pcm[: len(chunk)] = np.clip(chunk * 32767, -32768, 32767).astype(np.int16)
        self.clock.push(AudioItem(pcm.tobytes(), self.turn, self._offset))
        self._offset += SPF

    def feed(self, pcm: np.ndarray) -> None:
        self._pending = np.concatenate([self._pending, pcm.astype(np.float32)])
        while len(self._pending) >= SPF:
            self._push(self._pending[:SPF])
            self._pending = self._pending[SPF:]

    def finish(self) -> None:
        if len(self._pending):
            self._push(self._pending)
            self._pending = np.zeros(0, np.float32)
        self.clock.push(EndOfSpeech(self.turn))
