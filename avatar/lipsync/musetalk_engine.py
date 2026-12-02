"""Lip-sync temps réel MuseTalk 1.5 (UNet + VAE en fp16, avatar précalculé).

Reprend la boucle d'inférence de MuseTalk/scripts/realtime_inference.py, adaptée au streaming :
l'audio de la réponse arrive par morceaux, et chaque lot d'images est calculé avec un peu de
contexte audio avant/après (fenêtre whisper de ±0,2 s autour de chaque image).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from scipy.signal import resample_poly

from .. import config
from .prepare import load_or_prepare
from .weights import ensure_weights

log = logging.getLogger(__name__)

CONTEXT_SAMPLES = 4800  # 0,2 s à 24 kHz, de part et d'autre de la fenêtre
SAMPLES_PER_FEAT = 480  # whisper : 50 vecteurs/s -> 480 échantillons à 24 kHz


class MuseTalkEngine:
    def __init__(self):
        root = config.MUSETALK_DIR
        # Le code MuseTalk utilise des chemins relatifs (./models/...).
        os.chdir(root)
        sys.path.insert(0, str(root))
        ensure_weights(root / "models")

        from musetalk.utils.blending import get_image_blending
        from musetalk.utils.utils import load_all_model
        from transformers import AutoFeatureExtractor, WhisperModel

        self._blend = get_image_blending
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            log.warning("CUDA indisponible : MuseTalk sur CPU sera très lent.")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32

        t = time.time()
        vae, unet, pe = load_all_model(
            unet_model_path="models/musetalkV15/unet.pth",
            vae_type="sd-vae",
            unet_config="models/musetalkV15/musetalk.json",
            device=self.device,
        )
        self.pe = pe.to(self.device, self.dtype)
        vae.vae = vae.vae.to(self.device, self.dtype)
        unet.model = unet.model.to(self.device, self.dtype)
        self.vae, self.unet = vae, unet
        self.timesteps = torch.tensor([0], device=self.device)
        self.feature_extractor = AutoFeatureExtractor.from_pretrained("models/whisper")
        self.whisper = WhisperModel.from_pretrained("models/whisper").to(self.device, self.dtype).eval()
        self.whisper.requires_grad_(False)
        log.info("Modèles MuseTalk chargés en %.1f s", time.time() - t)

        self.avatar = load_or_prepare(config.AVATAR_VIDEO, config.CACHE_DIR, vae, self.device)
        self.avatar.latents = self.avatar.latents.to(self.device, self.dtype)
        n = len(self.avatar.frames)
        # Boucle aller-retour pour éviter un saut visible en fin de vidéo.
        self.n_cycle = 2 * n
        self._frame_of = [i if i < n else 2 * n - 1 - i for i in range(self.n_cycle)]
        self._pool = ThreadPoolExecutor(max_workers=4)
        self._lock = threading.Lock()  # un seul rendu GPU à la fois
        jpegs = list(self._pool.map(_jpeg, self.avatar.frames))
        self.idle_jpegs = [jpegs[self._frame_of[i]] for i in range(self.n_cycle)]
        self._warmup()

    def _warmup(self) -> None:
        t = time.time()
        silence = np.zeros(config.SAMPLES_PER_VIDEO_FRAME * 20, np.float32)
        self.render(silence, 0, config.LIPSYNC_CHUNK_FRAMES, 0)
        log.info("Préchauffage MuseTalk : %.0f ms", (time.time() - t) * 1000)

    @torch.no_grad()
    def _audio_prompts(self, audio24k: np.ndarray, first: int, n: int) -> torch.Tensor:
        """Caractéristiques audio [n, 50, 384] (10 vecteurs whisper x 5 couches par image)."""
        spf = config.SAMPLES_PER_VIDEO_FRAME
        ws = max(0, first * spf - CONTEXT_SAMPLES)
        we = min(len(audio24k), (first + n) * spf + CONTEXT_SAMPLES)
        seg16 = resample_poly(audio24k[ws:we], 2, 3).astype(np.float32)  # 24 kHz -> 16 kHz
        feats_in = self.feature_extractor(seg16, sampling_rate=16000, return_tensors="pt").input_features
        hidden = self.whisper.encoder(feats_in.to(self.device, self.dtype), output_hidden_states=True).hidden_states
        hidden = torch.stack(hidden, dim=2)[0]  # [1500, 5, 384]
        n_win = len(seg16) * 50 // 16000
        ws_feat = ws // SAMPLES_PER_FEAT
        total_feat = len(audio24k) // SAMPLES_PER_FEAT

        # Image f : vecteurs globaux [2f-4, 2f+6) (cf. AudioProcessor.get_whisper_chunk, padding 2+2),
        # mis à zéro hors de l'audio.
        g = 2 * torch.arange(first, first + n)[:, None] - 4 + torch.arange(10)[None, :]
        w = g - ws_feat
        valid = (g >= 0) & (g < total_feat) & (w >= 0) & (w < n_win)
        prompts = hidden[w.clamp(0, hidden.shape[0] - 1).to(self.device)]  # [n, 10, 5, 384]
        prompts = prompts * valid.to(self.device, self.dtype)[:, :, None, None]
        return prompts.reshape(n, 50, 384)

    @torch.no_grad()
    def render(self, audio24k: np.ndarray, first_frame: int, n_frames: int, avatar_idx: int) -> list[bytes]:
        with self._lock:
            return self._render(audio24k, first_frame, n_frames, avatar_idx)

    def _render(self, audio24k: np.ndarray, first_frame: int, n_frames: int, avatar_idx: int) -> list[bytes]:
        prompts = self.pe(self._audio_prompts(audio24k, first_frame, n_frames))
        fidx = [self._frame_of[(avatar_idx + j) % self.n_cycle] for j in range(n_frames)]
        latents = self.avatar.latents[fidx]
        pred = self.unet.model(latents, self.timesteps, encoder_hidden_states=prompts).sample
        faces = self.vae.decode_latents(pred)  # uint8 BGR [n, 256, 256, 3]
        return list(self._pool.map(self._compose, faces, fidx))

    def _compose(self, face: np.ndarray, fi: int) -> bytes:
        a = self.avatar
        x1, y1, x2, y2 = a.coords[fi]
        face = cv2.resize(face, (x2 - x1, y2 - y1))
        frame = self._blend(a.frames[fi], face, a.coords[fi], a.masks[fi], a.mask_boxes[fi])
        return _jpeg(frame)


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
    assert ok
    return buf.tobytes()
