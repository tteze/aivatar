"""Une conversation (une connexion navigateur) : tour de parole, interruptions, enchaînement des modèles.

États : "waiting" (attend l'utilisateur) -> "user_speaking" -> "thinking" -> "bot_speaking" -> "waiting".
La détection de fin de phrase reprend la logique de kyutai-labs/unmute : la prédiction de pause du
STT dépasse 0,6 -> on « vide » le STT (0,5 s de silence) pour récupérer les derniers mots, puis on répond.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from typing import Any

import numpy as np
from aiohttp import web

from . import config
from .av import AudioClock, SpeechStreamer
from .llm_client import AnthropicLLMClient, LLMClient, MockLLM
from .stt_client import FRAME_TIME_SEC, MockSTT, STTClient
from .tts_client import MockTTS, PocketTTSClient, TTSAudio, TTSClient, TTSWord

log = logging.getLogger(__name__)

PAUSE_THRESHOLD = 0.6  # au-dessus : l'utilisateur a fini sa phrase
INTERRUPT_THRESHOLD = 0.4  # en dessous pendant que l'avatar parle : interruption
UNINTERRUPTIBLE_SEC = 3.0  # début de session : l'annulation d'écho met un peu de temps à s'activer
INTERRUPTION_CHAR = "—"


class Session:
    def __init__(self, ws: web.WebSocketResponse):
        self.ws = ws
        self._send_lock = asyncio.Lock()
        self.stt = MockSTT() if config.MOCK_STT else STTClient()
        self.llm = (
            MockLLM() if config.MOCK_LLM
            else AnthropicLLMClient() if config.LLM_PROVIDER == "anthropic"
            else LLMClient()
        )
        self.clock = AudioClock(self._send_bytes, self._on_speech_start, self._on_speech_end)
        self.persona = config.PERSONA_FILE.read_text(encoding="utf-8").strip()
        self.history: list[dict[str, str]] = []
        self.state = "waiting"
        self.barge_in = config.BARGE_IN
        self.turn = 0
        self.response_task: asyncio.Task | None = None
        self.started = time.time()
        self.mic_buffer = np.zeros(0, np.float32)
        self.flush_end: float | None = None
        self.timings: dict[str, float] = {}

    # ---------- envoi vers le navigateur ----------

    async def _send_bytes(self, data: bytes) -> None:
        async with self._send_lock:
            await self.ws.send_bytes(data)

    async def emit(self, kind: str, **payload: Any) -> None:
        if self.ws.closed:
            return
        async with self._send_lock:
            await self.ws.send_str(json.dumps({"type": kind, **payload}, ensure_ascii=False))

    def _emit_soon(self, kind: str, **payload: Any) -> None:
        asyncio.get_running_loop().create_task(self.emit(kind, **payload))

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self._emit_soon("state", state=state)

    # ---------- cycle de vie ----------

    async def run(self) -> None:
        await self.stt.start()
        tasks = [
            asyncio.create_task(self.clock.run(), name="av-clock"),
            asyncio.create_task(self._stt_loop(), name="stt"),
        ]
        await self.emit("ready", mock=config.MOCK, mock_stt=config.MOCK_STT, barge_in=self.barge_in)
        if config.GREETING:
            self._start_response()
        try:
            async for msg in self.ws:
                if msg.type == web.WSMsgType.BINARY:
                    await self._on_mic(np.frombuffer(msg.data, dtype=np.int16))
                elif msg.type == web.WSMsgType.TEXT:
                    await self._on_control(json.loads(msg.data))
        finally:
            for t in tasks:
                t.cancel()
            if self.response_task:
                self.response_task.cancel()
            await self.stt.close()
            await self.llm.close()

    async def _on_control(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "text":  # saisie clavier (debug / sans micro)
            text = str(msg.get("text", "")).strip()
            if text:
                self.timings = {"end_of_speech": time.time()}
                if self.state in ("thinking", "bot_speaking"):
                    await self.interrupt()
                self.history.append({"role": "user", "content": text})
                await self.emit("user_text", text=text, final=True)
                self._start_response()
        elif kind == "interrupt":
            await self.interrupt()
        elif kind == "config":
            self.barge_in = bool(msg.get("barge_in", self.barge_in))

    # ---------- micro / STT ----------

    async def _on_mic(self, pcm16: np.ndarray) -> None:
        self.mic_buffer = np.concatenate([self.mic_buffer, pcm16.astype(np.float32) / 32768])
        while len(self.mic_buffer) >= config.STT_FRAME:
            frame, self.mic_buffer = self.mic_buffer[: config.STT_FRAME], self.mic_buffer[config.STT_FRAME :]
            await self._on_stt_frame(frame)

    async def _on_stt_frame(self, frame: np.ndarray) -> None:
        stt = self.stt
        await stt.send_audio(frame)
        if self.flush_end is not None:
            if stt.current_time > self.flush_end:  # le STT a fini de transcrire la fin de phrase
                self.flush_end = None
                self.timings["flush_done"] = time.time()
                self._start_response()
            return
        if self.state == "user_speaking" and stt.pause_prediction > PAUSE_THRESHOLD:
            self.timings = {"end_of_speech": time.time()}
            await self.emit("user_text", text="", final=True)
            self.flush_end = stt.current_time + stt.delay_sec
            zero = np.zeros(config.STT_FRAME, np.float32)
            for _ in range(math.ceil(stt.delay_sec / FRAME_TIME_SEC) + 1):
                await stt.send_audio(zero)
        elif (
            self.state in ("thinking", "bot_speaking")
            and self.barge_in
            and stt.pause_prediction < INTERRUPT_THRESHOLD
            and time.time() - self.started > UNINTERRUPTIBLE_SEC
        ):
            log.info("Interruption (VAD)")
            await self.interrupt()

    async def _stt_loop(self) -> None:
        async for word in self.stt.words():
            if not word:
                continue
            if self.state in ("thinking", "bot_speaking"):
                if not self.barge_in:
                    continue  # probablement l'écho de l'avatar
                log.info("Interruption (mot transcrit)")
                await self.interrupt()
            if self.state != "user_speaking":
                self._set_state("user_speaking")
                self.history.append({"role": "user", "content": ""})
                self.stt.pause_prediction = 0.0  # ne pas couper après le premier mot
            self.history[-1]["content"] += (" " if self.history[-1]["content"] else "") + word
            await self.emit("user_text", text=self.history[-1]["content"], final=False)

    # ---------- réponse de l'avatar ----------

    def _start_response(self) -> None:
        if self.response_task and not self.response_task.done():
            self.response_task.cancel()
        self.turn += 1
        self._set_state("thinking")
        self.response_task = asyncio.create_task(self._respond(self.turn), name=f"turn-{self.turn}")

    def _messages(self) -> list[dict[str, str]]:
        msgs = [{"role": "system", "content": self.persona}]
        for m in self.history:
            content = m["content"].strip().removesuffix(INTERRUPTION_CHAR).strip()
            if not content:
                continue
            if msgs[-1]["role"] == m["role"]:
                msgs[-1]["content"] += " " + content
            else:
                msgs.append({"role": m["role"], "content": content})
        if msgs[-1]["role"] != "user":  # premier message : l'avatar se présente
            msgs.append({"role": "user", "content": "Bonjour !"})
        return msgs

    async def _respond(self, turn: int) -> None:
        t_start = time.time()
        messages = self._messages()
        self.history.append({"role": "assistant", "content": ""})
        reply = self.history[-1]
        if config.MOCK_TTS:
            tts = MockTTS()
        elif config.TTS_BACKEND == "kyutai":
            tts = TTSClient()
        else:
            tts = PocketTTSClient()
        streamer = SpeechStreamer(self.clock, turn)

        async def pump_audio() -> None:
            first = True
            async for ev in tts.events():
                if isinstance(ev, TTSAudio):
                    if first:
                        self.timings["tts_first_audio"] = time.time()
                        first = False
                    streamer.feed(ev.pcm)
                elif isinstance(ev, TTSWord):
                    # Horodatage du mot dans l'audio du tour : le navigateur en déduit la forme de la bouche.
                    await self.emit("word", turn=turn, text=ev.text, start=ev.start, stop=ev.stop)
            streamer.finish()

        audio_task: asyncio.Task | None = None
        try:
            await tts.start()
            audio_task = asyncio.create_task(pump_audio())
            first = True
            async for word in self.llm.words(messages):
                if first:
                    self.timings["llm_first_word"] = time.time()
                    first = False
                reply["content"] += word
                await tts.send_text(word)
                await self.emit("bot_text", text=reply["content"].strip())
            await tts.send_eos()
            await audio_task
            # La fin de la parole est signalée par l'horloge (EndOfSpeech) -> _on_speech_end
            ref = self.timings.get("end_of_speech", t_start)
            lat = {k: round((v - ref) * 1000) for k, v in self.timings.items() if v >= ref}
            log.info("Tour %d — latences (ms depuis fin de parole) : %s", turn, lat)
            await self.emit("latency", values=lat)
        except asyncio.CancelledError:
            if audio_task:
                audio_task.cancel()
            raise
        except Exception as e:
            log.exception("Erreur pendant la réponse")
            if audio_task:
                audio_task.cancel()
            await self.emit("error", message=f"{type(e).__name__}: {e}")
            if self.turn == turn:
                self.clock.clear()
                self._set_state("waiting")
        finally:
            await tts.close()

    def _on_speech_start(self) -> None:
        self._set_state("bot_speaking")
        if "end_of_speech" in self.timings:
            ms = round((time.time() - self.timings["end_of_speech"]) * 1000)
            self._emit_soon("latency", values={"speech_start": ms})

    def _on_speech_end(self, turn: int) -> None:
        if turn == self.turn and self.state in ("thinking", "bot_speaking"):
            self._set_state("waiting")

    async def interrupt(self) -> None:
        if self.state not in ("thinking", "bot_speaking"):
            return
        if self.response_task and not self.response_task.done():
            self.response_task.cancel()
        self.clock.clear()
        if self.history and self.history[-1]["role"] == "assistant":
            self.history[-1]["content"] += INTERRUPTION_CHAR
        self._set_state("waiting")
        await self.emit("interrupted")
