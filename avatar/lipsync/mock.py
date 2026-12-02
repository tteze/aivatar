"""Avatar dessiné (sans modèle), dont la bouche s'ouvre selon le volume audio. Sert aux tests sans GPU."""

from __future__ import annotations

import math

import cv2
import numpy as np

from .. import config

W, H = 480, 560
N_CYCLE = 100  # 4 s de boucle de « respiration »


def _draw(i: int, mouth_open: float) -> np.ndarray:
    img = np.full((H, W, 3), (48, 38, 32), np.uint8)
    bob = int(4 * math.sin(2 * math.pi * i / N_CYCLE))
    cx, cy = W // 2, H // 2 - 20 + bob
    cv2.ellipse(img, (cx, cy + 230), (190, 120), 0, 180, 360, (120, 90, 70), -1)  # épaules
    cv2.ellipse(img, (cx, cy), (130, 165), 0, 0, 360, (150, 190, 225), -1)  # visage
    cv2.ellipse(img, (cx, cy - 120), (140, 80), 0, 180, 360, (40, 50, 70), -1)  # cheveux
    blink = (i % 75) in (0, 1, 2)
    for dx in (-48, 48):
        if blink:
            cv2.line(img, (cx + dx - 14, cy - 25), (cx + dx + 14, cy - 25), (40, 40, 40), 3)
        else:
            cv2.circle(img, (cx + dx, cy - 25), 11, (40, 40, 40), -1)
    h = int(4 + 34 * mouth_open)
    cv2.ellipse(img, (cx, cy + 75), (38, h), 0, 0, 360, (60, 40, 120), -1)
    cv2.putText(img, "MOCK", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    return img


def _jpeg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.JPEG_QUALITY])
    assert ok
    return buf.tobytes()


class MockLipSync:
    def __init__(self):
        self.n_cycle = N_CYCLE
        self.idle_jpegs = [_jpeg(_draw(i, 0.0)) for i in range(N_CYCLE)]

    def render(self, audio24k: np.ndarray, first_frame: int, n_frames: int, avatar_idx: int) -> list[bytes]:
        spf = config.SAMPLES_PER_VIDEO_FRAME
        out = []
        for j in range(n_frames):
            seg = audio24k[(first_frame + j) * spf : (first_frame + j + 1) * spf]
            rms = float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0
            out.append(_jpeg(_draw((avatar_idx + j) % N_CYCLE, min(1.0, rms * 8))))
        return out
