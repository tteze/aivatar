"""Configuration via variables d'environnement."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


# MOCK=1 : STT/LLM/TTS/lip-sync factices, pour tester l'interface et l'orchestration sans GPU.
# On peut aussi ne simuler que certaines briques : MOCK=lipsync ou MOCK=llm,tts
_mock = _env("MOCK", "0").lower()
_MOCK_ALL = _mock in ("1", "true", "yes", "on", "all")
_MOCK_SET = set() if _MOCK_ALL or _mock in ("0", "false", "no", "off") else {m.strip() for m in _mock.split(",")}
MOCK_STT = _MOCK_ALL or "stt" in _MOCK_SET
MOCK_LLM = _MOCK_ALL or "llm" in _MOCK_SET
MOCK_TTS = _MOCK_ALL or "tts" in _MOCK_SET
MOCK_LIPSYNC = _MOCK_ALL or "lipsync" in _MOCK_SET
MOCK = MOCK_STT or MOCK_LLM or MOCK_TTS or MOCK_LIPSYNC

STT_URL = _env("STT_URL", "ws://localhost:8090")
TTS_URL = _env("TTS_URL", "ws://localhost:8089")
LLM_URL = _env("LLM_URL", "http://localhost:8091")
LLM_MODEL = _env("LLM_MODEL", "ministral")  # ignoré par llama.cpp (un seul modèle servi)
LLM_TEMPERATURE = float(_env("LLM_TEMPERATURE", "0.4"))
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "300"))
KYUTAI_API_KEY = _env("KYUTAI_API_KEY", "public_token")
TTS_VOICE = _env("TTS_VOICE", "unmute-prod-website/developpeuse-3.wav")

PERSONA_FILE = Path(_env("PERSONA_FILE", str(ROOT / "persona.txt")))
GREETING = _bool("GREETING", True)
BARGE_IN = _bool("BARGE_IN", True)

MUSETALK_DIR = Path(_env("MUSETALK_DIR", "/opt/MuseTalk"))
CACHE_DIR = Path(_env("CACHE_DIR", str(ROOT / "cache")))
ASSETS_DIR = ROOT / "assets"
_avatar = _env("AVATAR_VIDEO", "")
if _avatar:
    AVATAR_VIDEO = Path(_avatar) if os.path.isabs(_avatar) else ASSETS_DIR / _avatar
else:
    AVATAR_VIDEO = MUSETALK_DIR / "data" / "video" / "yongen.mp4"

HTTP_PORT = int(_env("HTTP_PORT", "8080"))
HTTPS_PORT = int(_env("HTTPS_PORT", "8443"))  # 0 pour désactiver
JPEG_QUALITY = int(_env("JPEG_QUALITY", "80"))
# Nombre d'images générées d'avance avant de démarrer la lecture d'une réponse.
PREBUFFER_FRAMES = int(_env("PREBUFFER_FRAMES", "6"))
# Taille des lots MuseTalk (en images de 40 ms).
LIPSYNC_CHUNK_FRAMES = int(_env("LIPSYNC_CHUNK_FRAMES", "12"))

# Constantes audio/vidéo
SAMPLE_RATE = 24000  # Kyutai STT/TTS travaillent en 24 kHz
STT_FRAME = 1920  # 80 ms
FPS = 25
SAMPLES_PER_VIDEO_FRAME = SAMPLE_RATE // FPS  # 960 = 40 ms
