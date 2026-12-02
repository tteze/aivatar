"""Préparation de l'avatar MuseTalk (une fois par vidéo, mise en cache).

Pour chaque image de la vidéo source : boîte du bas du visage, latents VAE (entrée de l'UNet),
masque de fusion (face parsing). Équivalent de `Avatar.prepare_material()` de
MuseTalk/scripts/realtime_inference.py, mais les 68 points du visage viennent de `face-alignment`
(même convention iBUG-68 que DWPose), ce qui évite la dépendance mmcv/mmpose.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

log = logging.getLogger(__name__)

CACHE_VERSION = "v1"
MAX_SECONDS = 30
MAX_SIDE = 1024
EXTRA_MARGIN = 10  # MuseTalk v1.5 : marge sous le menton
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class AvatarData:
    frames: list[np.ndarray]  # BGR, N images source
    coords: list[tuple[int, int, int, int]]  # boîte visage (x1, y1, x2, y2) par image
    masks: list[np.ndarray]  # masque de fusion par image
    mask_boxes: list[tuple[int, int, int, int]]
    latents: torch.Tensor  # [N, 8, 32, 32]


def read_frames(path: Path, fps: int = 25) -> list[np.ndarray]:
    if path.suffix.lower() in IMAGE_EXT:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(path)
        return [_limit_size(img)]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    frames, i, next_t = [], 0, 0.0
    while len(frames) < MAX_SECONDS * fps:
        ok, img = cap.read()
        if not ok:
            break
        t = i / src_fps
        while t + 1e-6 >= next_t and len(frames) < MAX_SECONDS * fps:  # ré-échantillonnage à 25 fps
            frames.append(_limit_size(img))
            next_t += 1 / fps
        i += 1
    cap.release()
    if not frames:
        raise RuntimeError(f"Aucune image lue dans {path}")
    return frames


def _limit_size(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2), interpolation=cv2.INTER_AREA)
    return img


def _face_box(fa, frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Boîte MuseTalk : du milieu du nez jusqu'au menton, élargie vers le haut (cf. get_landmark_and_bbox)."""
    res = fa.get_landmarks_from_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), return_bboxes=True)
    landmarks, _, boxes = res if isinstance(res, tuple) else (res, None, None)
    if not landmarks:
        return None
    # Plus grand visage
    k = int(np.argmax([(lm[:, 0].max() - lm[:, 0].min()) * (lm[:, 1].max() - lm[:, 1].min()) for lm in landmarks]))
    lm = landmarks[k].astype(np.int32)
    h, w = frame.shape[:2]
    half_face_y = lm[29][1]
    half_face_dist = lm[:, 1].max() - half_face_y
    upper = max(0, half_face_y - half_face_dist)
    x1, y1, x2, y2 = int(lm[:, 0].min()), int(upper), int(lm[:, 0].max()), int(lm[:, 1].max())
    if y2 - y1 <= 0 or x2 - x1 <= 0 or x1 < 0:
        if boxes is None:
            return None
        bx = boxes[k]
        x1, y1, x2, y2 = (int(v) for v in bx[:4])
    y2 = min(y2 + EXTRA_MARGIN, h)
    return max(0, x1), max(0, y1), min(w, x2), y2


def _cache_key(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return f"{h.hexdigest()[:16]}-{CACHE_VERSION}"


def load_or_prepare(video: Path, cache_root: Path, vae, device: str = "cuda") -> AvatarData:
    from musetalk.utils.blending import get_image_prepare_material
    from musetalk.utils.face_parsing import FaceParsing

    frames = read_frames(video)
    cache = cache_root / "avatars" / _cache_key(video)
    meta_file = cache / "meta.json"

    if meta_file.exists():
        log.info("Avatar en cache : %s (%d images)", cache, len(frames))
        meta = json.loads(meta_file.read_text())
        npz = np.load(cache / "masks.npz")
        masks = [npz[f"m{i}"] for i in range(len(frames))]
        latents = torch.load(cache / "latents.pt", map_location=device)
        return AvatarData(
            frames,
            [tuple(c) for c in meta["coords"]],
            masks,
            [tuple(c) for c in meta["mask_boxes"]],
            latents,
        )

    import face_alignment

    log.info("Préparation de l'avatar %s (%d images)... (une seule fois)", video, len(frames))
    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device, flip_input=False)
    coords: list[tuple[int, int, int, int] | None] = [_face_box(fa, f) for f in frames]
    del fa
    if all(c is None for c in coords):
        raise RuntimeError("Aucun visage détecté dans la vidéo de l'avatar.")
    # Images sans visage détecté : on reprend la boîte la plus proche.
    known = [i for i, c in enumerate(coords) if c is not None]
    for i, c in enumerate(coords):
        if c is None:
            coords[i] = coords[min(known, key=lambda j: abs(j - i))]
            log.warning("Pas de visage sur l'image %d, boîte voisine réutilisée", i)

    fp = FaceParsing(left_cheek_width=90, right_cheek_width=90)
    latents, masks, mask_boxes = [], [], []
    with torch.no_grad():
        for frame, (x1, y1, x2, y2) in zip(frames, coords):
            crop = cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
            latents.append(vae.get_latents_for_unet(crop))
            mask, box = get_image_prepare_material(frame, [x1, y1, x2, y2], fp=fp, mode="jaw")
            masks.append(mask)
            mask_boxes.append(tuple(int(v) for v in box))
    del fp
    latents_t = torch.cat(latents, dim=0)

    cache.mkdir(parents=True, exist_ok=True)
    torch.save(latents_t, cache / "latents.pt")
    np.savez_compressed(cache / "masks.npz", **{f"m{i}": m for i, m in enumerate(masks)})
    meta_file.write_text(json.dumps({"video": str(video), "coords": coords, "mask_boxes": mask_boxes}))
    log.info("Avatar prêt, cache : %s", cache)
    return AvatarData(frames, coords, masks, mask_boxes, latents_t)
