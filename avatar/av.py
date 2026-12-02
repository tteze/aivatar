"""Flux audio/vidéo vers le navigateur.

`AVClock` émet en continu, à 25 i/s, un paquet = 1 image JPEG + les 40 ms d'audio associées
(silence au repos). Le navigateur joue l'audio et affiche chaque image au moment où son audio
est joué : la synchro labiale est garantie par construction.

`SpeechStreamer` transforme l'audio d'une réponse (reçu du TTS au fil de l'eau) en paquets
lip-syncés, par lots, et les met dans la file de l'horloge.

Format binaire d'un paquet (little-endian) :
  u8 type=1 | u8 flags (bit0 = parle) | u16 0 | u32 seq | u32 nb octets audio | audio int16 | JPEG
"""

from __future__ import annotations

import asyncio
import collections
import logging
import math
import struct
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

import numpy as np

from . import config
from .lipsync import LipSyncEngine

log = logging.getLogger(__name__)

SPF = config.SAMPLES_PER_VIDEO_FRAME
SILENCE = bytes(SPF * 2)
HEADER = struct.Struct("<BBHII")


@dataclass
class AVItem:
    jpeg: bytes
    pcm: bytes  # int16, 960 échantillons
    idx: int  # indice dans la boucle d'avatar


@dataclass
class EndOfSpeech:
    turn: int


class AVClock:
    def __init__(
        self,
        engine: LipSyncEngine,
        send: Callable[[bytes], Awaitable[None]],
        on_speech_end: Callable[[int], None],
        on_speech_start: Callable[[], None],
    ):
        self.engine = engine
        self.send = send
        self.on_speech_end = on_speech_end
        self.on_speech_start = on_speech_start
        self.items: collections.deque[AVItem | EndOfSpeech] = collections.deque()
        self.idx = 0
        self.talking = False
        self.seq = 0
        self.underruns = 0

    def push(self, item: AVItem | EndOfSpeech) -> None:
        self.items.append(item)

    def clear(self) -> None:
        self.items.clear()
        self.talking = False

    def next_speech_idx(self, frames_ahead: int) -> int:
        """Indice de boucle auquel commencer une réponse dont la 1re image sera jouée dans `frames_ahead` images."""
        return (self.idx + len(self.items) + frames_ahead) % self.engine.n_cycle

    def _next(self) -> tuple[bytes, bytes, bool]:
        if not self.talking and self.items:
            ready = len(self.items) >= config.PREBUFFER_FRAMES or any(
                isinstance(it, EndOfSpeech) for it in self.items
            )
            if ready:
                self.talking = True
                self.on_speech_start()
        while self.talking and self.items:
            item = self.items.popleft()
            if isinstance(item, EndOfSpeech):
                self.talking = False
                self.on_speech_end(item.turn)
                break
            self.idx = (item.idx + 1) % self.engine.n_cycle
            return item.jpeg, item.pcm, True
        if self.talking:
            self.underruns += 1  # le lip-sync n'a pas suivi : image de repos + silence
        jpeg = self.engine.idle_jpegs[self.idx]
        self.idx = (self.idx + 1) % self.engine.n_cycle
        return jpeg, SILENCE, False

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        n = 0
        while True:
            n += 1
            delay = t0 + n / config.FPS - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.5:
                log.warning("Horloge AV en retard de %.0f ms, resynchronisation", -delay * 1000)
                t0 = loop.time() - n / config.FPS
            jpeg, pcm, talking = self._next()
            self.seq += 1
            await self.send(HEADER.pack(1, int(talking), 0, self.seq, len(pcm)) + pcm + jpeg)


class SpeechStreamer:
    """Audio TTS (float32 24 kHz, par morceaux) -> paquets lip-syncés dans l'horloge."""

    def __init__(self, engine: LipSyncEngine, clock: AVClock, turn: int):
        self.engine = engine
        self.clock = clock
        self.turn = turn
        self._buf = np.zeros(config.SAMPLE_RATE * 8, np.float32)
        self._len = 0
        self._done_frames = 0
        self._finished = False
        self._wake = asyncio.Event()
        self._start_idx: int | None = None
        self.first_frame_time: float | None = None

    def feed(self, pcm: np.ndarray) -> None:
        need = self._len + len(pcm)
        if need > len(self._buf):
            self._buf = np.concatenate([self._buf, np.zeros(max(need, len(self._buf)), np.float32)])
        self._buf[self._len : need] = pcm
        self._len = need
        self._wake.set()

    def finish(self) -> None:
        self._finished = True
        self._wake.set()

    def _next_batch(self) -> int:
        """Nombre d'images calculables maintenant (avec 0,2 s d'audio d'avance, sauf en fin de réponse)."""
        # Premier lot plus court pour démarrer vite.
        chunk = config.PREBUFFER_FRAMES if self._done_frames == 0 else config.LIPSYNC_CHUNK_FRAMES
        if self._finished:
            total = math.ceil(self._len / SPF)
            return min(chunk, total - self._done_frames)
        if self._len >= (self._done_frames + chunk) * SPF + 4800:
            return chunk
        return 0

    async def run(self) -> None:
        while True:
            n = self._next_batch()
            if n <= 0:
                if self._finished:
                    break
                self._wake.clear()
                await self._wake.wait()
                continue
            if self._start_idx is None:
                self._start_idx = self.clock.next_speech_idx(frames_ahead=2)
            first = self._done_frames
            audio = self._buf[: self._len]
            t = time.time()
            jpegs = await asyncio.to_thread(
                self.engine.render, audio, first, n, self._start_idx + first
            )
            log.debug("lip-sync %d images en %.0f ms", n, (time.time() - t) * 1000)
            for j, jpeg in enumerate(jpegs):
                f = first + j
                seg = audio[f * SPF : (f + 1) * SPF]
                pcm = np.zeros(SPF, np.int16)
                pcm[: len(seg)] = np.clip(seg * 32767, -32768, 32767).astype(np.int16)
                self.clock.push(AVItem(jpeg, pcm.tobytes(), (self._start_idx + f) % self.engine.n_cycle))
            if self.first_frame_time is None:
                self.first_frame_time = time.time()
            self._done_frames += n
        self.clock.push(EndOfSpeech(self.turn))
