# Service avatar : orchestrateur (aiohttp) + MuseTalk 1.5 + interface web.
# PyTorch récent (CUDA 12.8) pour supporter toutes les RTX, y compris la série 50 (Blackwell).
# La préparation de l'avatar utilise `face-alignment` au lieu de mmpose/DWPose (pas de mmcv à compiler).
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      git ffmpeg libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

# Code MuseTalk (commit figé) : on réutilise ses modules d'inférence (UNet, VAE, face parsing, blending).
ARG MUSETALK_REV=c7513c27150a86d8c11222a5058940269fd06196
RUN git clone https://github.com/TMElyralab/MuseTalk.git /opt/MuseTalk \
    && cd /opt/MuseTalk && git checkout ${MUSETALK_REV} && rm -rf .git

COPY docker/avatar/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

WORKDIR /app
COPY avatar ./avatar
COPY web ./web
COPY persona.txt ./persona.txt

ENV MUSETALK_DIR=/opt/MuseTalk \
    CACHE_DIR=/cache \
    TORCH_HOME=/cache/torch
EXPOSE 8080 8443
HEALTHCHECK --start-period=20m --interval=30s CMD curl -fs http://localhost:8080/health || exit 1
CMD ["python", "-m", "avatar.app"]
