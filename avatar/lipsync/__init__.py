"""Moteurs de lip-sync : MuseTalk (GPU) ou factice (MOCK=1).

Un moteur expose :
  - `n_cycle` : nombre d'images de la boucle d'avatar (aller + retour de la vidéo source) ;
  - `idle_jpegs[i]` : image JPEG de repos pour l'indice de boucle i ;
  - `render(audio24k, first_frame, n_frames, avatar_idx)` : images JPEG (25 fps) dont la bouche
    suit l'audio `audio24k[first_frame*960 : (first_frame+n_frames)*960]`. `audio24k` contient
    tout l'audio de la réponse reçu jusque-là (le moteur y prend du contexte avant/après).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class LipSyncEngine(Protocol):
    n_cycle: int
    idle_jpegs: list[bytes]

    def render(
        self, audio24k: np.ndarray, first_frame: int, n_frames: int, avatar_idx: int
    ) -> list[bytes]: ...


def load_engine(mock: bool) -> LipSyncEngine:
    if mock:
        from .mock import MockLipSync

        return MockLipSync()
    from .musetalk_engine import MuseTalkEngine

    return MuseTalkEngine()
