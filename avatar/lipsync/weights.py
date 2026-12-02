"""Téléchargement (une fois) des poids MuseTalk depuis HuggingFace, dans <MUSETALK_DIR>/models."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

log = logging.getLogger(__name__)

# (repo HF, fichier dans le repo, chemin local relatif à models/)
WEIGHTS = [
    ("TMElyralab/MuseTalk", "musetalkV15/musetalk.json", "musetalkV15/musetalk.json"),
    ("TMElyralab/MuseTalk", "musetalkV15/unet.pth", "musetalkV15/unet.pth"),
    ("stabilityai/sd-vae-ft-mse", "config.json", "sd-vae/config.json"),
    ("stabilityai/sd-vae-ft-mse", "diffusion_pytorch_model.safetensors", "sd-vae/diffusion_pytorch_model.safetensors"),
    ("openai/whisper-tiny", "config.json", "whisper/config.json"),
    ("openai/whisper-tiny", "model.safetensors", "whisper/model.safetensors"),
    ("openai/whisper-tiny", "preprocessor_config.json", "whisper/preprocessor_config.json"),
    # Face parsing (BiSeNet) : le dépôt MuseTalk le télécharge depuis Google Drive ; miroir HF ici.
    # Chargé avec torch.load(weights_only=True) (défaut de PyTorch >= 2.6) : pas d'exécution de code.
    ("ManyOtherFunctions/face-parse-bisent", "79999_iter.pth", "face-parse-bisent/79999_iter.pth"),
    ("ManyOtherFunctions/face-parse-bisent", "resnet18-5c106cde.pth", "face-parse-bisent/resnet18-5c106cde.pth"),
]


def ensure_weights(models_dir: Path) -> None:
    for repo, filename, local in WEIGHTS:
        dest = models_dir / local
        if dest.exists():
            continue
        log.info("Téléchargement %s/%s", repo, filename)
        src = hf_hub_download(repo_id=repo, filename=filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
